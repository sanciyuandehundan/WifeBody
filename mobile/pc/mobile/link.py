"""PC UDP port 18766 (protocol.md): pairing, handshake, roaming sessions, and optional P2P BT DHT."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

from cryptography.exceptions import InvalidTag

from . import bt_pan
from .config import load_transport_config
from .crypto import Seen, b64, day, dht_key, hk, link_key, open_sealed, seal, stamp, unb64, x25519_pair
from .dht import Node
from .mail_beacon import MailBeaconClient
from .net import addr, global_ipv6, lan_interfaces, lan_ipv4, lan_route
from .session import Session, session_keys
from .store import Device, Store

logger = logging.getLogger("mobile.link")
_MSG = json.loads(Path(__file__).with_name("messages.json").read_text(encoding="utf-8"))["link"]
PAIRING_SECONDS = 300
IP_UNICAST_IF = getattr(socket, "IP_UNICAST_IF", 31)  # Windows SDK ws2ipdef.h


@dataclass
class Pairing:
    secret: bytes
    private: object
    public: bytes
    until: float
    uri: str
    expires_at: float
    answered: dict = field(default_factory=dict)       # Phone pubkey -> cached pair reply (prevents lost first reply)


class _Port(asyncio.DatagramProtocol):
    def __init__(self, link: "Link") -> None:
        self.link = link

    def datagram_received(self, data: bytes, address) -> None:
        self.link.received(data, address[:2])

    def error_received(self, exc: Exception) -> None:      # Ignore Windows UDP port-unreachable ICMP callbacks
        pass


class Link:
    def __init__(self, store: Store, *, port: int | None = None, on_session=lambda session, device: None,
                 on_ended=lambda session, device: None, on_paired=lambda device: None,
                 on_here=lambda message: None, on_pan=None, on_mail=lambda note: None,
                 local: bool = False, bootstrap=None) -> None:
        self.transport = load_transport_config(store.settings)
        self.store = store
        self.port = self.transport.link_port if port is None else port
        self.on_session, self.on_ended, self.on_paired = on_session, on_ended, on_paired
        self.on_here, self.on_pan, self.on_mail = on_here, on_pan, on_mail
        self._mail_lock = asyncio.Lock()
        self._mail_task = None
        self._mail_last = store.settings.get("mail_published")
        self._mail_due = store.settings.get("mail_due", 0.0)
        self.local = local
        self.bootstrap = self.transport.dht_bootstrap if bootstrap is None else bootstrap
        self.sessions: dict[bytes, tuple[Session, Device]] = {}
        self.pairing: Pairing | None = None
        self.dht: Node | None = None
        self._seen = Seen()
        self._v4 = self._v6 = None
        self._win_socket = None
        self._interfaces = ()
        self._if_index = 0
        self._last_here: dict | None = None
        self._published = 0.0
        self._tasks: list[asyncio.Task] = []
        self._upkeep: asyncio.Task | None = None

    @property
    def name(self) -> str:
        return self.store.settings.get("name") or socket.gethostname()

    async def start(self) -> None:
        """Bind IPv4/IPv6 UDP port; raises OSError if already in use."""
        loop = asyncio.get_running_loop()
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.bind(("0.0.0.0", self.port))
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            if os.name == "nt":
                self._win_socket = sock
                self._if_index = 0
                self._refresh_interfaces()
            self._v4, _ = await loop.create_datagram_endpoint(lambda: _Port(self), sock=sock)
        except BaseException:
            sock.close()
            raise
        self.port = self._v4.get_extra_info("sockname")[1]       # Unit tests may pass port=0
        try:
            sock = socket.socket(socket.AF_INET6, socket.SOCK_DGRAM)
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            sock.bind(("::", self.port))
            self._v6, _ = await loop.create_datagram_endpoint(lambda: _Port(self), sock=sock)
        except OSError:
            logger.info(_MSG["no_ipv6"])
        self._tasks.append(asyncio.create_task(self._watch()))

    def stop(self) -> None:
        for session, _device in list(self.sessions.values()):
            session.hang_up()
        for task in self._tasks:
            task.cancel()
        if self._mail_task:
            self._mail_task.cancel()
        if self.dht:
            self.dht.save()
        self._win_socket = None
        for port in (self._v4, self._v6):
            if port:
                port.close()

    def _refresh_interfaces(self) -> None:
        try:
            current = lan_interfaces()
        except OSError as exc:
            logger.warning(_MSG["enum_lan_failed"], exc)
            return
        if current != self._interfaces:
            self._interfaces = current
            logger.info(_MSG["lan_egress"], ", ".join(
                f"{n.name} if_index={n.index} {n.address}" for n in current) or _MSG["none"])

    def send(self, data: bytes, address) -> None:
        port = self._v6 if ":" in address[0] else self._v4
        if port:
            try:
                if port is self._v4 and self._win_socket is not None:
                    nic = lan_route(self._interfaces, address[0])
                    index = nic.index if nic else 0
                    if index != self._if_index:
                        # Winsock expects network-byte-order DWORD; pass bytes to avoid signed overflow for index >= 128.
                        value = socket.htonl(index).to_bytes(4, "little")
                        self._win_socket.setsockopt(socket.IPPROTO_IP, IP_UNICAST_IF, value)
                        self._if_index = index
                    # Proactor transport.sendto queues sends; send directly so DHT cannot revert the interface first.
                    self._win_socket.sendto(data, address)
                else:
                    port.sendto(data, address)
            except OSError as exc:
                if data.startswith((b"WM1", b"WP1")):
                    logger.warning(_MSG["reply_failed"], addr(*address[:2]), self._if_index, exc)

    def received(self, data: bytes, address) -> None:
        if data[:1] == b"d":
            if self.dht:
                self.dht.received(data, address)
        elif data[:3] == b"WP1":
            self._pair(data, address)
        elif data[:3] == b"WM1":
            self._handshake(data, address)
        elif data[:2] == b"WC":
            entry = self.sessions.get(data[2:6])
            if entry:
                session, device = entry
                first = not session.got["pkg"]
                session.received(data, address)
                if first and session.got["pkg"]:
                    logger.info("%s connected (%s), first valid packet, pkg=%d", device.name, addr(*address[:2]), session.got["pkg"])

    # -- Current reachable PC addresses --
    def here(self, *, nodes: bool = True) -> dict:
        guard_bt_pan = bool(self.store.settings.get("bt_pan_guard", True))
        away = [addr(ip, self.port) for ip in global_ipv6(exclude_bt_pan=guard_bt_pan)]
        if mapped := self.store.settings.get("mapped_ipv4"):
            away.append(mapped)
        if self.store.find == "dht" and self.dht and self.dht.external():
            away.append(addr(*self.dht.external()))
        here = {"type": "here", "name": self.name, "find": self.store.find,
                "lan": [addr(ip, self.port) for ip in lan_ipv4()], "away": away,
                "transport": self.transport.to_pairing_dict()}
        if nodes and self.store.find == "dht" and self.dht:
            here["nodes"] = self.dht.good()
        return here

    async def _watch(self) -> None:
        """Poll every 30s for address changes, sync BT hotspot guard, and refresh DHT records."""
        while True:
            if self._win_socket is not None:
                self._refresh_interfaces()
            if self.on_pan:
                st = await asyncio.to_thread(bt_pan.sync_preference, self.store.settings.get("bt_pan_guard"))
                self.on_pan(st.protected if st.available else None)
            await self._follow_find()
            here = self.here(nodes=False)
            changed = here != self._last_here
            self._last_here = here
            if changed:
                update = self.here()
                for session, _device in self.sessions.values():
                    session.message(update)
                self.on_here(update)
            if self.store.find == "mail" and self.store.settings.get("mail_dpapi"):
                if self._mail_task is None or self._mail_task.done():
                    self._mail_task = asyncio.create_task(self.publish_mail())
            if self.dht and (changed or time.time() - self._published > 3600):
                await self.publish()
            await asyncio.sleep(30)

    async def save_mail(self, config) -> None:
        """Serialize with auto-publish so clearing/switching accounts cannot be overwritten by stale tasks."""
        async with self._mail_lock:
            if config is None:
                self.store.set(mail_dpapi=None, mail_published=None, mail_due=0.0)
            else:
                self.store.save_mail(config)
            self._mail_last, self._mail_due = None, 0.0
            self.on_mail(_MSG["mail_cleared"] if config is None else _MSG["mail_saved"])

    async def publish_mail(self, config=None) -> bool:
        async with self._mail_lock:
            if config is None and (self.store.find != "mail" or not self.store.settings.get("mail_dpapi")):
                return False
            here = self.here(nodes=False)
            devices = list(self.store.devices.values())
            signature = [here["away"], sorted(b64(d.dev) for d in devices)]
            if config is None and (not devices or not here["away"] or
                                   (signature == self._mail_last and time.time() < self._mail_due)):
                return False
            try:
                current = config or self.store.mail_config
                client = MailBeaconClient(**current)
                folder = await asyncio.to_thread(client.publish, devices, here)
                if config is None and self.store.find != "mail":
                    return False
                due = time.time() + 6 * 3600
                self.store.save_mail(current, published=signature, due=due)
            except Exception:
                if config is None:
                    self._mail_last, self._mail_due = signature, time.time() + 300
                self.on_mail(_MSG["mail_sync_failed"])
                return False
            self._mail_last, self._mail_due = signature, due
            note = _MSG["mail_verified"] if not devices else _MSG["mail_updated"]
            if not here["away"]:
                note += _MSG["mail_no_away"]
            if folder == "INBOX":
                note += _MSG["mail_inbox_fallback"]
            self.on_mail(note)
            return True

    async def _follow_find(self) -> None:
        """Join as a full DHT peer when enabled; stop immediately when switching away (audit-1117)."""
        if self.store.find == "dht" and self.dht is None:
            self.dht = Node(self.send, cache=self.store.dht_file, local=self.local, bootstrap=self.bootstrap)
            self._upkeep = asyncio.create_task(self.dht.maintain())
            self._tasks.append(self._upkeep)
            await self.dht.join()
        elif self.store.find != "dht" and self.dht is not None:
            self.dht.save()
            self.dht = None
            if self._upkeep is not None:
                self._upkeep.cancel()
                self._upkeep = None

    async def publish(self) -> None:
        if not self.dht:
            return
        here = self.here(nodes=False)
        devices = list(self.store.devices.values())
        any_stored = not devices
        for device in devices:
            took = await self.dht.put(dht_key(device.key, day()), b"pc", seal(device.key, stamp(here), b"pc"))
            logger.info(_MSG["dht_published"], device.name, took)
            if took > 0:
                any_stored = True
        # If wake-from-sleep got 0 takers, keep _published stale so the next 30s tick retries immediately.
        if any_stored:
            self._published = time.time()

    # -- Pairing --
    def begin_pairing(self) -> str:
        """Create a one-time pairing QR code; invalidates any prior code and keeps keys in memory only."""
        private, public = x25519_pair()
        secret = os.urandom(32)
        lan = ",".join(addr(ip, self.port) for ip in lan_ipv4())
        uri = f"wife://pair?v=1&pc={b64(public)}&s={b64(secret)}&n={quote(self.name)}&l={lan}"
        self.pairing = Pairing(secret, private, public, time.monotonic() + PAIRING_SECONDS,
                               uri, time.time() + PAIRING_SECONDS)
        logger.info(_MSG["pairing_started"], lan)
        return uri

    def pairing_status(self) -> dict:
        p = self.pairing
        if p and time.monotonic() > p.until:
            self.pairing = None
        elif p and p.secret is not None:
            return dict(active=True, uri=p.uri, expires_at=p.expires_at)
        return dict(active=False, uri="", expires_at=0.0)

    def end_pairing(self) -> None:
        """Hide pairing code; retain cached successful reply for 60s in case the phone missed it (audit-1117)."""
        if self.pairing is not None and self.pairing.answered and time.monotonic() <= self.pairing.until:
            return
        self.pairing = None

    def _pair(self, data: bytes, address) -> None:
        pairing = self.pairing
        if pairing is None:
            logger.warning(_MSG["pair_reject_no_code"], addr(*address[:2]))
            return
        if time.monotonic() > pairing.until:
            logger.warning(_MSG["pair_reject_expired"], addr(*address[:2]))
            return
        if len(data) < 35 + 28:
            logger.warning(_MSG["pair_reject_short"], addr(*address[:2]))
            return
        head, phone = data[:35], data[3:35]
        if self._win_socket is not None:
            self._refresh_interfaces()
        if phone in pairing.answered:
            return self.send(pairing.answered[phone], address)
        if pairing.secret is None:
            logger.warning(_MSG["pair_reject_used"], addr(*address[:2]))
            return
        try:
            request = open_sealed(hk(pairing.secret, b"pair"), data[35:], head)
        except InvalidTag:
            logger.warning(_MSG["pair_reject_bad_mac"], addr(*address[:2]))
            return
        if not self._seen.fresh(request):
            logger.warning(_MSG["pair_reject_replay"], addr(*address[:2]))
            return
        key = link_key(pairing.private, pairing.public, phone, pairing.secret, pc_side=True)
        pairing.secret = pairing.private = None
        pairing.uri = ""
        pairing.until = time.monotonic() + 60
        device = self.store.add(os.urandom(8), str(request.get("name") or _MSG["default_phone_name"])[:40], key)
        reply = head + seal(key, stamp({**self.here(), "type": "paired", "dev": b64(device.dev)}), head)
        pairing.answered[phone] = reply
        self.send(reply, address)
        logger.info(_MSG["paired"], device.name)
        self.on_paired(device)

    # -- Handshake and WAN reconnect --
    def _handshake(self, data: bytes, address) -> None:
        device = self.store.devices.get(data[3:11])
        if device is None:
            return
        head = data[:11]
        try:
            message = open_sealed(device.key, data[11:], head)
        except InvalidTag:
            return
        kind = message.get("type")
        if kind in ("offer", "where") and self._win_socket is not None:
            self._refresh_interfaces()
        if kind == "offer":
            entry = self.sessions.get(unb64(message.get("sid", "")))
            if entry and entry[1] is device and getattr(entry[0], "answer_id", None) == message.get("id"):
                return self._send_answer(entry[0], address)
        if not self._seen.fresh(message):
            return
        if kind == "where":
            self.send(head + seal(device.key, stamp(self.here()), head), address)
        elif kind == "offer":
            self._answer(device, message, head, address)

    def _send_answer(self, session: Session, address) -> None:
        self.send(session.answer, address)
        nic = lan_route(self._interfaces, address[0])
        route = f"{nic.name} if_index={nic.index} {nic.address.ip}" if nic else _MSG["system_default_route"]
        if self._win_socket is not None and ":" not in address[0] and self._if_index != (nic.index if nic else 0):
            route += _MSG["route_switch_failed"].format(if_index=self._if_index)
        session.answer_path = _MSG["answer_path"].format(addr=addr(*address[:2]), route=route)

    def _ended(self, sid: bytes, session: Session, device: Device) -> None:
        self.sessions.pop(sid, None)
        got = _MSG["got_sep"].join(f"{k} {v}" for k, v in session.got.items())
        extra = "" if session.got["pkg"] else f", {session.answer_path}"
        logger.info(_MSG["disconnected"], device.name, got,
                    time.monotonic() - session.heard, extra)
        self.on_ended(session, device)

    def _answer(self, device: Device, offer: dict, head: bytes, address) -> None:
        for sid, (old, owner) in list(self.sessions.items()):
            if owner is device:
                old.close()
        sid, e_phone = unb64(offer["sid"]), unb64(offer["e"])
        private, e_pc = x25519_pair()
        to_pc, to_phone = session_keys(private, e_phone, device.key, sid, e_phone, e_pc)
        session = Session(self.send, sid, to_phone, to_pc, address, ping=float(offer.get("ping") or 5))
        session.answer_id = offer["id"]
        session.answer = head + seal(device.key, stamp({"type": "answer", "sid": offer["sid"], "re": offer["id"],
                                                        "e": b64(e_pc)}), head)
        self.sessions[sid] = (session, device)
        session.on_closed = lambda: self._ended(sid, session, device)
        self._send_answer(session, address)
        logger.info(_MSG["handshake_answer"], device.name, session.answer_path)
        self.on_session(session, device)
        self._tasks = [t for t in self._tasks if not t.done()] + [asyncio.create_task(session.run())]
