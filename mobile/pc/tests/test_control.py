"""Real loopback HTTP and UDP tests isolating host, WAN, NICs, registry, and user data."""
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import segno

_FIX = json.loads((Path(__file__).with_name("fixtures") / "test_control.json").read_text(encoding="utf-8"))

from mobile import bt_pan, control, relay_capture
from mobile.bridge import Bridge
from mobile.crypto import b64
from mobile.her import Her
from mobile.mail_beacon import MailBeaconClient, decode_here_uri
from mobile.store import Store
from tests.phone import Phone

PC = Path(__file__).resolve().parents[1]


def request(info, path, body=None, *, expected=200, token=None):
    conn = HTTPConnection("127.0.0.1", info["port"], timeout=5)
    auth = info["token"] if token is None else token
    headers = {"Authorization": f"Bearer {auth}"} if auth else {}
    try:
        conn.request("GET" if path == "status" else "POST", "/v1/" + path,
                     json.dumps(body).encode() if body is not None else None, headers)
        response = conn.getresponse()
        assert response.getheader("Content-Type") == "application/json; charset=utf-8"
        result = json.loads(response.read())
        assert response.status == expected, result
        return result
    finally:
        conn.close()


def test_headless_entry_and_shutdown(tmp_path):
    assert not (PC / "wife-addon.json").exists()
    script = """
import sys
from pathlib import Path
sys.modules["PySide6"] = None
from mobile import net, bt_pan
net.PORT = 0
bt_pan.sync_preference = lambda _: bt_pan.PanStatus(False, False, False)
from mobile.her import Her
Her._subscribe = lambda self: {}
import main
main.ROOT = Path(sys.argv[1])
assert main.main() == 0
assert "mobile.window" not in sys.modules
"""
    proc = subprocess.Popen([sys.executable, "-c", script, str(tmp_path), "--headless"], cwd=PC)
    path = tmp_path / "data" / "ctrl.json"
    try:
        deadline = time.monotonic() + 10
        while not path.exists():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        info = json.loads(path.read_text(encoding="utf-8"))
        assert info["pid"] > 0 and len(bytes.fromhex(info["token"])) == 32
        assert request(info, "shutdown", token="", expected=401)["error"]
        assert request(info, "shutdown") == {"ok": True}
        assert proc.wait(10) == 0 and not path.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


@pytest.fixture
async def api(tmp_path, monkeypatch):
    bridge = Bridge(tmp_path)
    bridge.link.port = 0
    monkeypatch.setattr(control, "Bridge", lambda _: bridge)
    monkeypatch.setattr(Her, "start", lambda self: None)
    monkeypatch.setattr(bt_pan, "sync_preference", lambda _: bt_pan.PanStatus(True, False, True))
    monkeypatch.setattr(relay_capture, "endpoints", lambda: [("a", _FIX["endpoint_name"])])
    monkeypatch.setattr(bridge, "starts_with_windows", lambda: False)
    monkeypatch.setattr("mobile.link.global_ipv6", lambda **kwargs: [])
    monkeypatch.setattr("mobile.link.lan_ipv4", lambda: ["192.168.1.2"])
    path = bridge.store.folder / "ctrl.json"
    task = asyncio.create_task(control.serve(tmp_path))
    while not path.exists() and not task.done():
        await asyncio.sleep(0.01)
    if task.done():
        await task
    info = json.loads(path.read_text(encoding="utf-8"))
    assert info["pid"] == os.getpid()

    async def call(*args, **kwargs):
        return await asyncio.to_thread(request, info, *args, **kwargs)

    try:
        yield call, bridge
    finally:
        await call("shutdown")
        await asyncio.wait_for(task, 5)
        assert not path.exists()


def check_qr(result):
    matrix = result["qr_matrix"]
    assert all(type(pixel) is bool for row in matrix for pixel in row)
    assert matrix == [list(row) for row in segno.make(result["uri"], error="m").matrix_iter(border=2)]


async def test_auth_pair_address_and_forget(api):
    call, bridge = api
    for path in ("status", "pair/begin", "settings", "mail", "device/forget", "pan_guard", "shutdown"):
        assert (await call(path, token="wrong", expected=401))["error"]
    initial = await call("status")
    assert not initial["devices"] and not initial["phones"] and not initial["pairing"]["active"]
    assert initial["endpoints"] == [dict(id="a", name=_FIX["endpoint_name"])]
    await call("pair/begin")
    assert (await call("pair/cancel"))["ok"] and bridge.link.pairing is None
    await call("pair/begin")
    bridge.link.pairing.until = time.monotonic() - 1
    assert not (await call("status"))["pairing"]["uri"]
    pair = await call("pair/begin")
    check_qr(pair)
    assert 295 < pair["expires_at"] - time.time() <= 300
    assert (await call("status"))["pairing"] == dict(active=True, uri=pair["uri"], expires_at=pair["expires_at"])
    phone = await Phone().open()
    try:
        address = ("127.0.0.1", bridge.link.port)
        await phone.pair(pair["uri"], address)
        await phone.dial(address)
        assert not (await call("status"))["phones"]
        phone.session.ping()
        status = await call("status")
        assert status["pairing"] == dict(active=False, uri="", expires_at=0.0)
        _m = json.loads((Path(__file__).resolve().parent.parent / "mobile" / "messages.json").read_text(encoding="utf-8"))
        assert status["phones"] == [dict(name=_FIX["phone_name"], doing=_m["bridge"]["kind_wireless"] + _m["bridge"]["connected_suffix"])]
        device, = status["devices"]
        assert device["dev"] == b64(phone.dev) and device["paired"] > 0 and "key" not in device
        body = dict(dev=device["dev"])
        result = await call("device/here_uri", body)
        check_qr(result)
        assert not result["has_away"] and decode_here_uri(phone.key, phone.dev, result["uri"])["away"] == []
        await call("settings", dict(mapped_ipv4="8.8.8.8:18766"))
        result = await call("device/here_uri", body)
        assert result["has_away"] and decode_here_uri(phone.key, phone.dev, result["uri"])["away"] == ["8.8.8.8:18766"]
        assert (await call("device/forget", body))["ok"]
        assert not (await call("status"))["phones"] and not Store(bridge.store.folder).devices
        await call("device/here_uri", body, expected=400)
    finally:
        phone.transport.close()


async def test_settings_and_pan(api, monkeypatch):
    call, bridge = api
    registry = MagicMock()
    monkeypatch.setattr("mobile.bridge.winreg", registry)
    monkeypatch.setattr(bridge, "starts_with_windows", lambda: registry.SetValueEx.called)
    for invalid in (dict(find="bad"), dict(relay_remote=1), dict(mail_dpapi="oops"),
                    dict(mapped_ipv4="192.168.0.1:9"), dict(mapped_ipv4="8.8.8.8:65536")):
        await call("settings", dict(starts_with_windows=True, **invalid), expected=400)
    registry.SetValueEx.assert_not_called()
    changes = dict(relay_endpoint="a", relay_bluetooth=False, relay_remote=True, starts_with_windows=True,
                   mapped_ipv4="8.8.8.8:18766", find="dht")
    status = (await call("settings", changes))["status"]
    assert registry.SetValueEx.call_args.args[-1].endswith('main.py" --headless')
    assert changes.items() <= status.items() and status["away"] == [changes["mapped_ipv4"]]
    assert (await call("settings", dict(mapped_ipv4="", find="pair")))["status"]["away"] == []
    owner = threading.current_thread()

    def change(on):
        assert threading.current_thread() is not owner
        return on, bt_pan.PanStatus(True, True, True)

    monkeypatch.setattr(bt_pan, "set_protected", change)
    assert (await call("pan_guard", dict(enabled=True)))["ok"]
    assert not (await call("pan_guard", dict(enabled=False)))["ok"]
    status = await call("status")
    assert status["bt_pan_available"] and status["bt_pan_protected"] and status["bt_pan_guard"]


async def test_mail_save_verify_and_clear(api, monkeypatch):
    call, bridge = api
    await call("settings", dict(find="mail"))
    saved = dict(host="imap.gmail.com", port=993, user="test@example.invalid", password="dummy-only")
    attempts = []

    def publish(client, devices, here):
        attempts.append(client.password)
        if client.password != saved["password"]:
            raise OSError(client.password)
        return "Drafts"

    monkeypatch.setattr(MailBeaconClient, "publish", publish)
    assert (await call("mail", dict(saved, test=False)))["ok"] and not attempts
    await call("mail", dict(saved, host="other.invalid", password="", test=True), expected=400)
    assert (await call("mail", dict(saved, password="", test=True)))["ok"]
    assert attempts == [saved["password"]]
    failed = await call("mail", dict(saved, password="bad-secret", test=True))
    assert not failed["ok"] and "bad-secret" not in failed["message"]
    status = await call("status")
    assert status["mail_note"] == failed["message"] and saved["password"] not in str(status)
    assert status["mail_config"] == dict(host=saved["host"], port=993, user=saved["user"],
                                         has_password=True, provider="Gmail")
    assert Store(bridge.store.folder).mail_config == saved
    await call("mail/clear")
    assert not (await call("status"))["mail_config"]["has_password"]
    assert Store(bridge.store.folder).mail_config is None


async def test_mail_auto_infer_and_push_on_pair_connect(api):
    call, bridge = api
    assert (await call("status"))["find"] == "ipv6"
    # Pass only email and app password; infer IMAP host/993 and switch find mode to mail.
    res = await call("mail", dict(user="alice@gmail.com", password="app-secret", test=False))
    assert res["ok"]
    status = await call("status")
    assert status["find"] == "mail"
    assert status["mail_config"] == dict(
        host="imap.gmail.com", port=993, user="alice@gmail.com", has_password=True, provider="Gmail"
    )
    # Unknown domain without explicit host must still be rejected.
    await call("mail", dict(user="alice@unknown.invalid", password="app-secret", test=False), expected=400)

    # After QR pairing connects, automatically push mail_cfg over the E2E encrypted channel.
    pair = await call("pair/begin")
    phone = await Phone().open()
    try:
        address = ("127.0.0.1", bridge.link.port)
        await phone.pair(pair["uri"], address)
        await phone.dial(address)
        got = []
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            msg = await asyncio.wait_for(phone.messages.get(), 2)
            got.append(msg)
            if msg.get("type") == "mail_cfg":
                break
        mail_msgs = [m for m in got if m.get("type") == "mail_cfg"]
        assert mail_msgs == [dict(
            type="mail_cfg",
            host="imap.gmail.com",
            port=993,
            user="alice@gmail.com",
            password="app-secret",
            force=False,
        )]
    finally:
        phone.transport.close()
