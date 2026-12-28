import asyncio
import ipaddress
import json
import socket
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, Mock

import pytest

from mobile import ble, net
from mobile.link import IP_UNICAST_IF, Link

_FIX = json.loads((Path(__file__).with_name("fixtures") / "test_transport.json").read_text(encoding="utf-8"))


def test_windows_lan_uses_physical_gateway_and_direct_subnets(monkeypatch):
    rows = [
        ("Mihomo", "", "198.18.0.1", True), ("VPN", "", "10.50.1.1", True),
        ("Ethernet", "Wintun", "10.50.1.2", True), ("vEthernet", "Hyper-V", "10.50.1.3", False),
        ("test", "", "198.19.1.1", True), ("unused", "", "169.254.1.1", False),
        ("loop", "", "127.0.0.1", False), ("WLAN", "Wi-Fi", "10.51.75.121", True),
        ("LAN", "Ethernet", "192.168.5.4", False),
    ]
    monkeypatch.setattr(net, "_adapters", lambda: [
        NS(name=n, description=d, index=i, gateway=g, metric=i, status=1, kind=6)
        for i, (n, d, _, g) in enumerate(rows, 1)])
    monkeypatch.setattr(net.psutil, "net_if_addrs", lambda: {
        n: [NS(family=socket.AF_INET, address=ip, netmask="255.255.0.0")] for n, _, ip, _ in rows})
    interfaces = net.lan_interfaces()
    assert [n.name for n in interfaces] == ["WLAN", "LAN"]
    assert net.lan_route(interfaces, "10.50.165.109").index == 8
    assert net.lan_route(interfaces, "192.168.5.1").index == 9


def test_switch_on_same_bound_socket_before_each_send():
    link = Link(NS(settings={}))
    link._v4 = Mock()
    sock = link._win_socket = Mock()
    link._interfaces = (net.Lan(11, "WLAN", ipaddress.IPv4Interface("10.51.75.121/16"), True, 35),)
    events = []
    sock.setsockopt.side_effect = lambda level, opt, value: events.append((level, opt, int.from_bytes(value, "big")))
    sock.sendto.side_effect = lambda data, addr: events.append(addr[0])
    for host in ("10.50.165.109", "172.31.0.1", "8.8.8.8", "192.168.1.2", "198.18.0.1", "127.0.0.1"):
        link.send(b"x", (host, 18766))
    lan, default = (socket.IPPROTO_IP, IP_UNICAST_IF, 11), (socket.IPPROTO_IP, IP_UNICAST_IF, 0)
    assert events == [lan, "10.50.165.109", "172.31.0.1", default, "8.8.8.8",
                      lan, "192.168.1.2", default, "198.18.0.1", "127.0.0.1"]
    link._v4.sendto.assert_not_called()
    link._interfaces = (net.Lan(130, "WLAN", ipaddress.IPv4Interface("10.51.1.2/16"), True, 35),)
    link.send(b"x", ("10.50.165.109", 18766))
    assert events[-2:] == [(socket.IPPROTO_IP, IP_UNICAST_IF, 130), "10.50.165.109"]


def test_zero_packet_disconnect_logs_target_and_egress_interface(caplog):
    link = Link(NS(settings={}))
    link._win_socket = Mock()
    link._interfaces = (net.Lan(11, "WLAN", ipaddress.IPv4Interface("10.51.75.121/16"), True, 35),)
    link._if_index = 11
    session = NS(answer=b"WM1ans", got={"pkg": 0, "audio": 0, "msg": 0}, heard=0.0)
    device = NS(name="iPhone")
    link.sessions[b"1234"] = (session, device)
    with caplog.at_level("INFO", logger="mobile.link"):
        link._send_answer(session, ("10.50.165.109", 18766))
        link._ended(b"1234", session, device)
    _m = json.loads((Path(__file__).resolve().parent.parent / "mobile" / "messages.json").read_text(encoding="utf-8"))
    _ans = _m["link"]["answer_path"].format(addr="10.50.165.109:18766", route="WLAN if_index=11 10.51.75.121")
    assert _ans in caplog.text


@pytest.mark.parametrize("fault", ["services", "timeout", "audio"])
async def test_ble_fault_wakes_reader_and_disconnects_once(monkeypatch, fault):
    monkeypatch.setattr(ble, "WRITE_TIMEOUT", .02)
    device, disconnected = Mock(), Mock()
    client = NS(is_connected=True, _backend=NS(_requester=device), disconnect=AsyncMock(),
                stop_notify=AsyncMock(side_effect=OSError()), write_gatt_char=AsyncMock(side_effect=RuntimeError()))
    conn = ble.BLEConnection(client, "ctrl", NS(max_write_without_response_size=20), "tx",
                             on_disconnect=disconnected)
    conn.watch_services()
    reader = asyncio.create_task(conn.read_frame())
    await asyncio.sleep(0)
    if fault == "services":
        device.add_gatt_services_changed.call_args.args[0](device, None)
    else:
        if fault == "timeout":
            async def hang(*args, **kwargs):
                await asyncio.Event().wait()
            client.write_gatt_char.side_effect = hang
        with pytest.raises(OSError):
            await (conn.write_ctrl(b"x") if fault == "timeout" else conn.write_audio(b"x"))
    with pytest.raises(EOFError):
        await asyncio.wait_for(reader, 1)
    assert conn.closed
    await conn.aclose()
    disconnected.assert_called_once()
    client.disconnect.assert_awaited_once()
    device.remove_gatt_services_changed.assert_called_once_with(device.add_gatt_services_changed.return_value)
