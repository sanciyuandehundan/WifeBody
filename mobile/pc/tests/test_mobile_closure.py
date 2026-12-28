"""WifeLink closure tests: BT PAN traffic guard (IPv6 RA and adapter filtering), voiceprint enrollment,
USB > Wi-Fi/BT PAN > BLE priority, departure address push, DHT zero-taker retry, and audit-1117 bounds."""
from __future__ import annotations

import asyncio
import json
import socket
from pathlib import Path
from types import SimpleNamespace

import av
import numpy as np
import pytest

from mobile import bencode, bt_pan, net
from mobile.crypto import b64, seal, x25519_pair
from mobile.her import Her, WifeError
from mobile.link import Link
from mobile.relay import Relay, Wireless
from mobile.relay_wire import (
    BLE, CONTROL, MESSAGE, USB, fields, frame, metadata, read_record, record, usb_keys,
)
from mobile.session import MAX_EARLY, MAX_JOINED, MESSAGE as SESS_MSG, Session
from mobile.store import Device, Store
from tests.test_her import Wife, session as fake_session
from tests.test_relay import FakeBLEConnection

_FIX = json.loads((Path(__file__).with_name("fixtures") / "test_mobile_closure.json").read_text(encoding="utf-8"))


def _encode_phone_opus(seconds: float = 1.8, amp: float = 4000.0) -> str:
    """Generate a protocol.md 16 kHz 20 ms framed Opus recording (2-byte big-endian length prefix)."""
    encoder = av.CodecContext.create("libopus", "w")
    encoder.sample_rate, encoder.layout, encoder.format = 16000, "mono", "s16"
    encoder.bit_rate = 24000
    encoder.open()
    total = int(16000 * seconds)
    t = np.arange(total, dtype=np.float32)
    pcm = (amp * np.sin(2 * np.pi * 220.0 * t / 16000.0)).astype(np.int16)
    out = bytearray()
    for start in range(0, total - 319, 320):
        af = av.AudioFrame.from_ndarray(pcm[start:start + 320].reshape(1, -1), format="s16", layout="mono")
        af.sample_rate = 16000
        for pkt in encoder.encode(af):
            raw = bytes(pkt)
            out += len(raw).to_bytes(2, "big") + raw
    return b64(bytes(out))


def test_bt_pan_ipv6_ra_guard_and_chinese_adapter_filter_and_auto_sync():
    assert _FIX["pan_desc_zh"] in bt_pan._QUERY_SCRIPT and "BTH\\MS_BTHPAN*" in bt_pan._QUERY_SCRIPT
    assert "-RouterDiscovery Disabled" in bt_pan._APPLY_TEMPLATE

    # Must report unprotected when IPv4 IgnoreDefaultRoutes is Enabled but IPv6 RouterDiscovery is still Enabled.
    half_open = json.dumps([
        {"index": 9, "metric": 9999, "defaults": 0, "alias": _FIX["bt_adapter_zh"], "family": "IPv4", "ignore": "Enabled", "router_discovery": "Disabled", "state": "Connected"},
        {"index": 9, "metric": 9999, "defaults": 0, "alias": _FIX["bt_adapter_zh"], "family": "IPv6", "ignore": "Enabled", "router_discovery": "Enabled", "state": "Connected"},
    ])
    assert bt_pan.parse_status(half_open) == bt_pan.PanStatus(True, False, True, 1, partial=True)

    state = {"ignore": "Disabled", "rd": "Enabled"}

    def runner(script: str) -> str:
        if "ConvertTo-Json" in script:
            return json.dumps([
                {"index": 9, "metric": 9999, "defaults": 0, "alias": _FIX["bt_adapter_zh"], "family": "IPv4", "ignore": state["ignore"], "router_discovery": "Disabled", "state": "Connected"},
                {"index": 9, "metric": 9999, "defaults": 0, "alias": _FIX["bt_adapter_zh"], "family": "IPv6", "ignore": state["ignore"], "router_discovery": state["rd"], "state": "Connected"},
            ])
        if "$mode = 'Enabled'" in script:
            state["ignore"], state["rd"] = "Enabled", "Disabled"
        else:
            state["ignore"], state["rd"] = "Disabled", "ControlledByDHCP"
        return ""

    synced = bt_pan.sync_preference(True, runner=runner, admin_check=lambda: True)
    assert synced.available and synced.protected


def test_net_keeps_bt_pan_local_ipv4_but_strips_cellular_public_ipv6(monkeypatch):
    monkeypatch.setattr(net, "_adapters", lambda: ())
    monkeypatch.setattr(net.psutil, "net_if_stats", lambda: {
        "WLAN": SimpleNamespace(isup=True),
        _FIX["bt_adapter_zh"]: SimpleNamespace(isup=True),
        "Ethernet 2": SimpleNamespace(isup=True),  # English-named hotspot NIC with 172.20.10.x subnet
    })
    monkeypatch.setattr(net.psutil, "net_if_addrs", lambda: {
        "WLAN": [
            SimpleNamespace(family=socket.AF_INET, address="192.168.31.15"),
            SimpleNamespace(family=socket.AF_INET6, address="240e:3a1:100::15"),
        ],
        _FIX["bt_adapter_zh"]: [
            SimpleNamespace(family=socket.AF_INET, address="172.20.10.2"),
            SimpleNamespace(family=socket.AF_INET6, address="2408:8409:dead::2%13"),
        ],
        "Ethernet 2": [
            SimpleNamespace(family=socket.AF_INET, address="172.20.10.3"),
            SimpleNamespace(family=socket.AF_INET6, address="2409:8900:beef::3"),
        ],
    })
    assert net.lan_ipv4() == ["172.20.10.2", "172.20.10.3", "192.168.31.15"]
    assert net.global_ipv6(exclude_bt_pan=True) == ["240e:3a1:100::15"]
    assert "2408:8409:dead::2" in net.global_ipv6(exclude_bt_pan=False)


async def test_relay_network_kind_reports_bt_pan_and_cellular_accurately():
    dev = Device(b"devnet01", "iphone", bytes(32), 0)
    leases = []

    async def api(method, body):
        leases.append((method, body["network"], body["metered"]))
        return {"ready": True}

    relay = Relay(lambda: {dev.dev: dev}, {}, api, lambda *_: None)

    def make_wireless(ip: str):
        sess = SimpleNamespace(addr=(ip, 18766), closed=False)
        wire = Wireless(SimpleNamespace(device=dev, session=sess), lambda: True)
        return relay._new_path(wire, "wireless")

    assert relay._network_kind(make_wireless("172.20.10.1")) == "bt_pan"
    assert relay._network_kind(make_wireless("192.168.1.8")) == "wifi"
    assert relay._network_kind(make_wireless("2409:8900:1234::9")) == "cellular"
    await relay._lease(make_wireless("172.20.10.1"), True)
    await relay._lease(make_wireless("2409:8900:1234::9"), True)
    assert leases == [("mobile.relay", "bluetooth", False), ("mobile.relay", "cellular", True)]


async def test_phone_voiceprint_uses_only_addon_rpc(tmp_path):
    device = Device(b"vpphone1", "iPhone", bytes(range(32)), 0)
    her = Her(tmp_path / "chat", [device])
    calls = []

    def request(method, body, *, upload, timeout):
        calls.append((method, body["action"], upload))
        return {"count": 1 if body["action"] == "add" else 0}

    her.client = SimpleNamespace(request=request)
    await her._refresh_voiceprints()
    assert her.voiceprints == 0
    sess = fake_session()
    her.connected(sess, device)
    phone = her.phones[device.dev]

    # 1. Too-short or silent recordings are rejected without incrementing count.
    await her._enroll(phone, {"type": "enroll", "opus": _encode_phone_opus(seconds=0.4)})
    assert sess.sent[-1]["error_code"] == "too_short" and her.voiceprints == 0
    await her._enroll(phone, {"type": "enroll", "opus": _encode_phone_opus(seconds=1.8, amp=0.0)})
    assert sess.sent[-1]["error_code"] == "no_voice" and her.voiceprints == 0

    from mobile.voice import his_recording
    borderline = _encode_phone_opus(seconds=1.5, amp=4500.0)
    assert len(his_recording(borderline)) == 24000 * 2
    assert len(his_recording(_encode_phone_opus(seconds=1.48))) < 24000 * 2
    await her._enroll(phone, {"opus": borderline})
    assert {"type": "voiceprint", "count": 1} in sess.sent
    await her._enroll(phone, {"clear": True})
    assert her.voiceprints == 0
    assert [(m, a) for m, a, _ in calls] == [("voiceprint", a) for a in ("count", "add", "clear")]
    assert calls[1][2].startswith(b"RIFF") and calls[0][2] is calls[2][2] is None

    def reject(*args, **kwargs):
        raise WifeError(_FIX["paired_phone_required"], status=403)

    her.client.request = reject
    await her._enroll(phone, {"opus": _encode_phone_opus(seconds=1.8)})
    assert _FIX["paired_phone_required"] in sess.sent[-1]["error"] and her.voiceprints == 0


async def test_channel_priority_usb_over_wireless_over_ble_and_away_pushes_here(tmp_path):
    device = Device(b"prio0001", "iPhone", bytes(range(32)), 0)
    here_payload = {"type": "here", "name": "PC", "find": "dht", "lan": ["192.168.1.2:18766"], "away": ["[240e::1]:18766"]}
    her = Her(tmp_path / "chat", [device], here=lambda: here_payload)
    her.client, her.awake = Wife(), True

    # Build real encrypted USB stream, wireless session, and BLE link.
    usb_received = []

    async def fake_iphone_usb(reader, writer):
        hello = await read_record(reader)
        priv, pub = x25519_pair()
        keys = usb_keys(priv, hello[4:], device.key, hello, pub)
        from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
        inc = ChaCha20Poly1305(keys[:32])
        writer.write(frame(device.dev + seal(device.key, {"e": b64(pub), "messages": True}, hello + device.dev)))
        await writer.drain()
        parts = USB(reader, writer, keys, device).messages
        got_n = 0
        try:
            while True:
                enc = await read_record(reader)
                got_n += 1
                plain = inc.decrypt(got_n.to_bytes(12, "big"), enc, b"WMR1")
                t, r, s, smp, pay = fields(plain)
                if t == MESSAGE:
                    msg = parts.feed(r, s, smp, pay)
                    if msg is not None:
                        usb_received.append(msg)
        except (EOFError, asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    srv = await asyncio.start_server(fake_iphone_usb, "127.0.0.1", 0)
    async with srv:
        host, port = srv.sockets[0].getsockname()[:2]
        r, w = await asyncio.open_connection(host, port)
        usb_wire = await USB.authenticate(r, w, {device.dev: device})
        ble_conn = FakeBLEConnection(device, max_ctrl_size=180, messages=True)
        ble_wire = await BLE.authenticate(ble_conn, {device.dev: device})
        wifi = fake_session()
        try:
            her._bluetooth(ble_wire, True)
            her.connected(wifi, device)
            her._usb(usb_wire, True)
            await asyncio.sleep(0.05)

            # 1. When all three transports are active, prefer USB.
            usb_count_before = len(usb_received)
            wifi_count_before = len(wifi.sent)
            her._tell_all({"type": "reply", "text": _FIX["reply_usb"], "final": False})
            await asyncio.sleep(0.05)
            assert any(m.get("text") == _FIX["reply_usb"] for m in usb_received[usb_count_before:])
            assert len(wifi.sent) == wifi_count_before

            # 2. After USB disconnects, fall back to Wi-Fi/BT PAN wireless session.
            usb_wire.close()
            her._usb(usb_wire, False)
            her._tell_all({"type": "reply", "text": _FIX["reply_wireless"], "final": False})
            assert wifi.sent[-1]["text"] == _FIX["reply_wireless"]

            # 3. After wireless disconnects, fall back to BLE and push fresh `here` address on departure.
            wifi.closed = True
            her.ended(wifi, device)
            ble_conn.received_messages.clear()
            her._presence(True)
            await ble_conn.until(lambda: here_payload in ble_conn.received_messages)
            assert any(m.get("type") == "state" and m.get("away") is True for m in ble_conn.received_messages)
        finally:
            usb_wire.close()
            await ble_wire.aclose()


async def test_dht_publish_retries_when_zero_nodes_took_and_audit1117_bounds(tmp_path):
    store = Store(tmp_path)
    store.add(b"devdht01", "iPhone", bytes(range(32)))
    link = Link(store, port=0, local=True, bootstrap=())
    calls = [0]

    class FakeDht:
        def external(self):
            return None

        def good(self):
            return []

        async def put(self, *_args):
            calls[0] += 1
            return 0 if calls[0] == 1 else 3

    link.dht = FakeDht()
    await link.publish()
    assert link._published == 0.0  # Do not lock 1h cooldown when 0 nodes accept
    await link.publish()
    assert link._published > 0.0

    # Deeply nested or unclosed bencode raises ValueError instead of overflowing the stack.
    with pytest.raises(ValueError):
        bencode.decode(b"l" * 40 + b"e" * 40)
    with pytest.raises(ValueError):
        bencode.decode(b"d1:ai1e")

    # Session out-of-order buffer and max reassembly size bounds.
    s = Session(lambda *_: None, b"sid1", b"a" * 32, b"b" * 32, ("127.0.0.1", 9))
    for seq in range(2, MAX_EARLY + 20):
        s._deliver(seq, b"\x01chunk")
    assert len(s._early) == MAX_EARLY
    s2 = Session(lambda *_: None, b"sid2", b"a" * 32, b"b" * 32, ("127.0.0.1", 9))
    s2._joined = bytearray(MAX_JOINED - 2)
    s2._deliver(1, b"\x01abcd")
    assert s2.closed
