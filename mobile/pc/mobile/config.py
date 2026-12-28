"""Centralized mobile transport configuration (ports, usbmux endpoints, DHT bootstrap nodes).

Loaded from optional settings / environment variables so no module scatters hardcoded literals,
and exported in pairing/`here` payloads for mobile clients to sync automatically.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_LINK_PORT = 18766
DEFAULT_USB_PHONE_PORT = 24680
DEFAULT_USBMUX_HOST = "127.0.0.1"
DEFAULT_USBMUX_PORT = 27015
DEFAULT_DHT_BOOTSTRAP: tuple[tuple[str, int], ...] = (
    ("router.bittorrent.com", 6881),
    ("dht.transmissionbt.com", 6881),
    ("dht.libtorrent.org", 25401),
)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if raw.isdigit():
        val = int(raw)
        if 1 <= val <= 65535:
            return val
    return default


def parse_bootstrap_nodes(raw) -> tuple[tuple[str, int], ...]:
    """Parse bootstrap endpoints from a comma-separated string or list of `host:port` / `[host, port]`."""
    if not raw:
        return DEFAULT_DHT_BOOTSTRAP
    items = raw.split(",") if isinstance(raw, str) else list(raw)
    out: list[tuple[str, int]] = []
    for item in items:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            host = str(item[0]).strip()
            try:
                port = int(item[1])
            except (TypeError, ValueError):
                continue
            if host and 1 <= port <= 65535:
                out.append((host, port))
        elif isinstance(item, str) and ":" in item:
            host, port_s = item.strip().rsplit(":", 1)
            host = host.strip("[] ")
            if host and port_s.isdigit():
                port = int(port_s)
                if 1 <= port <= 65535:
                    out.append((host, port))
    return tuple(out) if out else DEFAULT_DHT_BOOTSTRAP


@dataclass(frozen=True)
class TransportConfig:
    link_port: int = DEFAULT_LINK_PORT
    usb_phone_port: int = DEFAULT_USB_PHONE_PORT
    usbmux_host: str = DEFAULT_USBMUX_HOST
    usbmux_port: int = DEFAULT_USBMUX_PORT
    dht_bootstrap: tuple[tuple[str, int], ...] = DEFAULT_DHT_BOOTSTRAP

    @property
    def usbmux_address(self) -> tuple[str, int]:
        return (self.usbmux_host, self.usbmux_port)

    def to_pairing_dict(self) -> dict:
        return {
            "link_port": self.link_port,
            "usb_phone_port": self.usb_phone_port,
            "dht_bootstrap": [f"{host}:{port}" for host, port in self.dht_bootstrap],
        }


def load_transport_config(settings: dict | None = None) -> TransportConfig:
    cfg = settings or {}
    link_port = int(cfg.get("link_port") or _env_int("WIFE_MOBILE_LINK_PORT", DEFAULT_LINK_PORT))
    usb_phone_port = int(cfg.get("usb_phone_port") or _env_int("WIFE_USB_PHONE_PORT", DEFAULT_USB_PHONE_PORT))
    usbmux_host = str(cfg.get("usbmux_host") or os.environ.get("WIFE_USBMUX_HOST") or DEFAULT_USBMUX_HOST).strip()
    usbmux_port = int(cfg.get("usbmux_port") or _env_int("WIFE_USBMUX_PORT", DEFAULT_USBMUX_PORT))
    bootstrap_raw = cfg.get("dht_bootstrap") or os.environ.get("WIFE_DHT_BOOTSTRAP")
    dht_bootstrap = parse_bootstrap_nodes(bootstrap_raw)
    return TransportConfig(
        link_port=link_port,
        usb_phone_port=usb_phone_port,
        usbmux_host=usbmux_host,
        usbmux_port=usbmux_port,
        dht_bootstrap=dht_bootstrap,
    )
