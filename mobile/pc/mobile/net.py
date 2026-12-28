"""Local adapter address inspection (no external calls; excludes BT PAN cellular IPv6 from public PC addresses)."""
from __future__ import annotations

import ctypes as ct
import ipaddress
import json
import logging
import os
import socket
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import psutil

from .config import load_transport_config

_MSG = json.loads(Path(__file__).with_name("messages.json").read_text(encoding="utf-8"))["net"]
BT_PAN_IPV4 = ipaddress.ip_network("172.20.10.0/28")  # iPhone Personal Hotspot (BT PAN / USB) point-to-point subnet
GLOBAL6 = ipaddress.ip_network("2000::/3")
PORT = load_transport_config().link_port
_BT_HINTS = ("apple mobile device ethernet", "bluetooth", "bthpan", "personal area")
_VIRTUAL_HINTS = ("loopback", "virtual", "tunnel", "tap", "tun", "vpn", "hyper-v")
_PRIVATE = tuple(map(ipaddress.IPv4Network, ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))


@dataclass(frozen=True)
class Lan:
    index: int
    name: str
    address: ipaddress.IPv4Interface
    gateway: bool
    metric: int


class _Adapter(ct.Structure):
    """iptypes.h IP_ADAPTER_ADDRESSES_LH prefix through Ipv4Metric."""


_Adapter._fields_ = [
    ("length", ct.c_uint32), ("index", ct.c_uint32), ("next", ct.POINTER(_Adapter)),
    ("adapter_name", ct.c_void_p), ("addresses", ct.c_void_p * 4), ("suffix", ct.c_void_p),
    ("description", ct.c_wchar_p), ("name", ct.c_wchar_p), ("mac", ct.c_byte * 8),
    ("mac_length", ct.c_uint32), ("flags", ct.c_uint32), ("mtu", ct.c_uint32),
    ("kind", ct.c_uint32), ("status", ct.c_uint32),
    ("ipv6_index", ct.c_uint32), ("zones", ct.c_uint32 * 16), ("prefix", ct.c_void_p),
    ("speeds", ct.c_uint64 * 2), ("wins", ct.c_void_p), ("gateway", ct.c_void_p), ("metric", ct.c_uint32),
]


def _adapters():
    # Windows if_nametoindex does not accept psutil friendly names; match by FriendlyName.
    size = ct.c_ulong(15 * 1024)
    while True:
        buf = ct.create_string_buffer(size.value)
        err = ct.windll.iphlpapi.GetAdaptersAddresses(socket.AF_INET, 0x80, None, buf, ct.byref(size))
        if err != 111:  # ERROR_BUFFER_OVERFLOW, adapter list grew
            break
    if err == 232:  # ERROR_NO_DATA
        return
    if err:
        raise ct.WinError(err)
    node = ct.cast(buf, ct.POINTER(_Adapter))
    while node:
        nic = node.contents
        yield nic
        node = nic.next


def _virtual(name: str) -> bool:
    name = name.lower()
    return any(hint in name for hint in _VIRTUAL_HINTS)


def _lan_adapter(nic) -> bool:
    return (nic.status == 1 and nic.kind in (6, 71) and nic.index > 0  # Ethernet / IEEE 802.11
            and not _virtual(f"{nic.name} {nic.description}"))


def lan_interfaces() -> tuple[Lan, ...]:
    result = []
    addresses = psutil.net_if_addrs()
    for nic in _adapters():
        if not _lan_adapter(nic):
            continue
        for entry in addresses.get(nic.name, ()):
            if entry.family != socket.AF_INET:
                continue
            ip = ipaddress.IPv4Interface((entry.address, entry.netmask or 32))
            if any(ip.ip in block for block in _PRIVATE):
                result.append(Lan(nic.index, nic.name, ip, bool(nic.gateway), nic.metric))
    return tuple(result)


@lru_cache(maxsize=256)
def lan_route(interfaces: tuple[Lan, ...], host: str) -> Lan | None:
    try:
        target = ipaddress.IPv4Address(host)
    except ValueError:
        return None
    block = next((b for b in _PRIVATE if target in b), None)
    if block is None:
        return None

    def rank(nic):
        subnet = nic.address.network
        return (subnet.prefixlen if target in subnet else -1, nic.gateway, nic.address.ip in block, -nic.metric)

    # Hotspots and gateway-less direct links only serve their own subnet.
    return max((n for n in interfaces if target in n.address.network or
                (n.gateway and not _is_bt_pan_nic(n.name, [n.address.ip]))), key=rank, default=None)


def addr(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


def _interfaces() -> dict[str, list[ipaddress._BaseAddress]]:
    stats = psutil.net_if_stats()
    by_nic: dict[str, list[ipaddress._BaseAddress]] = {}
    for name, entries in psutil.net_if_addrs().items():
        if not getattr(stats.get(name), "isup", False):
            continue
        ips = []
        for entry in entries:
            if entry.family in (socket.AF_INET, socket.AF_INET6):
                try:
                    ips.append(ipaddress.ip_address(entry.address.split("%")[0]))
                except ValueError:
                    continue
        if ips:
            by_nic[name] = ips
    return by_nic


def _is_bt_pan_nic(name: str, ips: list[ipaddress._BaseAddress]) -> bool:
    low = name.lower()
    if any(hint in low for hint in _BT_HINTS):
        return True
    return any(ip.version == 4 and ip in BT_PAN_IPV4 for ip in ips)


def lan_ipv4() -> list[str]:
    found = set()
    excluded = set()
    if os.name == "nt":
        try:
            excluded = {nic.name for nic in _adapters() if _virtual(nic.description or "")}
        except OSError as exc:
            logging.getLogger(__name__).warning(_MSG["read_adapter_failed"], exc)
    for name, ips in _interfaces().items():
        if name in excluded or _virtual(name):
            continue
        for ip in ips:
            if ip.version == 4 and any(ip in block for block in _PRIVATE):
                found.add(str(ip))
    return sorted(found)


def global_ipv6(*, exclude_bt_pan: bool = True) -> list[str]:
    """Return the PC's global IPv6 addresses, excluding cellular IPv6 assigned via BT PAN hotspot by default."""
    found = set()
    for name, ips in _interfaces().items():
        if exclude_bt_pan and _is_bt_pan_nic(name, ips):
            continue
        for ip in ips:
            if ip.version == 6 and ip in GLOBAL6:
                found.add(str(ip))
    return sorted(found)
