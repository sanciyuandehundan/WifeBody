"""Local control HTTP interface for WifeBody; shares Link's event loop, one request per connection."""
from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import secrets
import time
from http import HTTPStatus
from http.client import HTTPException, parse_headers
from pathlib import Path

from . import relay_capture
from .bridge import Bridge, provider, qr_matrix
from .crypto import b64
from .mail_beacon import PRESETS, encode_here_uri, infer_imap_host
from .store import _write

_MSG = json.loads(Path(__file__).with_name("messages.json").read_text(encoding="utf-8"))["control"]


class Control:
    def __init__(self, bridge: Bridge):
        self.bridge = bridge
        self.token = secrets.token_hex(32)
        self.shutdown = asyncio.Event()
        self._audio_lock = asyncio.Lock()
        self._refresh_at = 0.0

    async def status(self):
        # Enumerating WASAPI spawns a subprocess; throttle UI polling refreshes.
        async with self._audio_lock:
            if time.monotonic() >= self._refresh_at:
                rows = await asyncio.to_thread(relay_capture.endpoints)
                self._endpoints = [dict(id=i, name=name) for i, name in rows]
                self._refresh_at = time.monotonic() + 5
        bridge = self.bridge
        store = bridge.store
        settings = store.settings
        protected = bridge.her.bt_pan_protected
        mail = store.mail_config or {}
        host = mail.get("host", PRESETS["Gmail"])
        return dict(
            phones=[dict(name=n, doing=d) for n, d in bridge.phones()],
            devices=[dict(dev=b64(d.dev), name=d.name, paired=d.paired) for d in store.devices.values()],
            away=bridge.here()["away"], find=store.find, mapped_ipv4=settings.get("mapped_ipv4", ""),
            relay_endpoint=settings.get("relay_endpoint", ""),
            relay_bluetooth=settings.get("relay_bluetooth", True), relay_remote=settings.get("relay_remote", False),
            bt_pan_available=protected is not None, bt_pan_protected=protected,
            bt_pan_guard=settings.get("bt_pan_guard", False), endpoints=self._endpoints,
            starts_with_windows=bridge.starts_with_windows(), mail_presets=PRESETS,
            mail_config=dict(host=host, port=mail.get("port", 993), user=mail.get("user", ""),
                             has_password=bool(mail.get("password")), provider=provider(host)),
            mail_note=bridge.mail_note, pairing=bridge.link.pairing_status(),
        )

    async def mail(self, data):
        bridge = self.bridge
        raw_host = data.get("host", "")
        raw_port = data.get("port")
        user = data.get("user")
        password, test = data.get("password", ""), data.get("test", False)
        if raw_host is None:
            raw_host = ""
        if (not all(isinstance(s, str) for s in (raw_host, user, password)) or not user.strip()
                or not isinstance(test, bool)):
            raise ValueError(_MSG["check_imap"])
        host, user = raw_host.strip(), user.strip()
        port = 993 if raw_port is None else raw_port
        if not host:
            inferred = infer_imap_host(user)
            if inferred is not None:
                host, inferred_port = inferred
                if raw_port is None:
                    port = inferred_port
        if not host or type(port) is not int or not 1 <= port <= 65535:
            raise ValueError(_MSG["check_imap"])
        if not password:
            saved = bridge.store.mail_config or {}
            if (host, port) != (saved.get("host"), saved.get("port")) or not saved.get("password"):
                raise ValueError(_MSG["need_app_password"])
            password = saved["password"]
        config = dict(host=host, port=port, user=user, password=password)
        if test:
            ok = await bridge.test_mail(config)
        else:
            await bridge.link.save_mail(config)
            bridge.her._tell_all(bridge.link.here())
            bridge.her.sync_mail()
            ok = True
        return dict(ok=ok, message=bridge.mail_note)

    async def dispatch(self, method, path, body):
        bridge = self.bridge
        link = bridge.link
        if method == "GET" and path == "/v1/status":
            return await self.status()
        if method != "POST":
            return None
        if path == "/v1/pair/begin":
            uri = link.begin_pairing()
            return dict(uri=uri, expires_at=link.pairing.expires_at, qr_matrix=await asyncio.to_thread(qr_matrix, uri))
        if path == "/v1/pair/cancel":
            link.end_pairing()
        elif path in ("/v1/device/forget", "/v1/device/here_uri"):
            device = next((d for d in bridge.store.devices.values() if b64(d.dev) == body.get("dev")), None)
            if device is None:
                raise ValueError(_MSG["phone_not_found"])
            if path.endswith("/here_uri"):
                here = bridge.here()
                uri = encode_here_uri(device.key, device.dev, here)
                return dict(uri=uri, has_away=bool(here["away"]), qr_matrix=await asyncio.to_thread(qr_matrix, uri))
            bridge.forget(device.dev)
        elif path == "/v1/settings":
            try:
                bridge.update_settings(**body)
            except OSError:
                raise ValueError(_MSG["save_settings_failed"]) from None
            return dict(ok=True, status=await self.status())
        elif path == "/v1/pan_guard":
            if not isinstance(body.get("enabled"), bool):
                raise ValueError(_MSG["enabled_must_be_bool"])
            return await bridge.set_pan_guard(body["enabled"])
        elif path == "/v1/mail":
            return await self.mail(body)
        elif path == "/v1/mail/clear":
            await link.save_mail(None)
        elif path == "/v1/shutdown":
            self.shutdown.set()
        else:
            return None
        return dict(ok=True)

    async def request(self, reader):
        raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
        line, rest = raw.split(b"\r\n", 1)
        headers = parse_headers(io.BytesIO(rest))
        auth = headers.get_all("Authorization", [])
        if len(auth) != 1 or not secrets.compare_digest(auth[0].encode(), f"Bearer {self.token}".encode()):
            return 401, dict(error=_MSG["auth_failed"])
        method, path, _ = line.decode("ascii").split()
        size = int(headers.get("Content-Length", "0"))
        if not 0 <= size <= 65536 or "Transfer-Encoding" in headers:
            return 400, dict(error=_MSG["invalid_length"])
        payload = await asyncio.wait_for(reader.readexactly(size), 5) if size else b"{}"
        body = json.loads(payload.decode("utf-8"))
        if not isinstance(body, dict):
            return 400, dict(error=_MSG["body_must_be_object"])
        try:
            result = await self.dispatch(method, path, body)
        except ValueError as exc:
            return 400, dict(error=str(exc))
        return (200, result) if result is not None else (404, dict(error=_MSG["unknown_endpoint"]))

    async def handle(self, reader, writer):
        try:
            try:
                code, result = await self.request(reader)
            except (ValueError, HTTPException, asyncio.LimitOverrunError, asyncio.IncompleteReadError, asyncio.TimeoutError):
                code, result = 400, dict(error=_MSG["bad_request_or_timeout"])
            except Exception:
                logging.exception(_MSG["request_failed_log"])
                code, result = 500, dict(error=_MSG["operation_failed"])
            data = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode()
            writer.write((f"HTTP/1.1 {code} {HTTPStatus(code).phrase}\r\n"
                          "Content-Type: application/json; charset=utf-8\r\n"
                          f"Content-Length: {len(data)}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n").encode() + data)
            await writer.drain()
        finally:
            writer.close()


async def serve(root: Path):
    bridge = Bridge(root)
    await bridge.open()
    path = bridge.store.folder / "ctrl.json"
    try:
        control = Control(bridge)
        async with await asyncio.start_server(control.handle, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            _write(path, json.dumps(dict(port=port, token=control.token, pid=os.getpid())))
            await control.shutdown.wait()
    finally:
        try:
            await bridge.close()
        finally:
            path.unlink(missing_ok=True)
