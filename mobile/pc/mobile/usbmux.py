"""Apple Mobile Device Service, adapted from USBPhoneSpeaker (MIT; see ios/App/THIRD_PARTY_NOTICES.txt)."""
from __future__ import annotations

import asyncio
import json
import plistlib
import socket
import struct
from pathlib import Path

from .config import load_transport_config

_MSG = json.loads(Path(__file__).with_name("messages.json").read_text(encoding="utf-8"))["usbmux"]

_TRANSPORT = load_transport_config()
SERVICE = _TRANSPORT.usbmux_address
PHONE_PORT = _TRANSPORT.usb_phone_port
HEADER = struct.Struct("<IIII")


async def exchange(reader, writer, command, **fields):
    body = plistlib.dumps({"MessageType": command, "ClientVersionString": "WifeLink",
                           "ProgName": "WifeLink", "kLibUSBMuxVersion": 3, **fields})
    writer.write(HEADER.pack(HEADER.size + len(body), 1, 8, 1) + body)
    await writer.drain()
    size, version, kind, tag = HEADER.unpack(await reader.readexactly(HEADER.size))
    if not HEADER.size < size <= 1024 * 1024 or (version, kind, tag) != (1, 8, 1):
        raise OSError(_MSG["invalid_data"])
    try:
        return plistlib.loads(await reader.readexactly(size - HEADER.size))
    except plistlib.InvalidFileException as exc:
        raise OSError(_MSG["invalid_plist"]) from exc


async def devices(address=SERVICE):
    reader, writer = await asyncio.open_connection(*address)
    try:
        reply = await exchange(reader, writer, "ListDevices")
        return [item["DeviceID"] for item in reply.get("DeviceList", [])
                if item.get("Properties", {}).get("ConnectionType") == "USB"]
    finally:
        writer.close()


async def connect(device, address=SERVICE, port=PHONE_PORT):
    reader, writer = await asyncio.open_connection(*address)
    try:
        reply = await exchange(reader, writer, "Connect", DeviceID=device, PortNumber=socket.htons(port))
        if reply.get("Number") != 0:
            raise OSError(_MSG["connect_failed"].format(number=reply.get("Number")))
        writer.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8192)
        writer.transport.set_write_buffer_limits(high=8192, low=2048)
        return reader, writer
    except (OSError, asyncio.IncompleteReadError, asyncio.CancelledError):
        writer.close()
        raise
