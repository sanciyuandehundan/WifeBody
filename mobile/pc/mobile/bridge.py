"""Shares a single asyncio loop for mobile connectivity and host IPC."""
from __future__ import annotations

import asyncio
import ipaddress
import json
import sys
import winreg
from pathlib import Path

_MSG = json.loads(Path(__file__).with_name("messages.json").read_text(encoding="utf-8"))["bridge"]

import segno

from . import bt_pan
from .her import Her
from .link import Link
from .mail_beacon import PRESETS
from .store import FIND, Store

RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_NAME = "WifeBodyMobile"


def qr_matrix(text: str, border=2) -> list[list[bool]]:
    return [list(map(bool, row)) for row in segno.make(text, error="m").matrix_iter(border=border)]


def provider(host):
    return next((k for k, v in PRESETS.items() if v == host), _MSG["custom_imap"])


class Bridge:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.mail_note = ""
        self._pan_lock = asyncio.Lock()
        self.store = Store(root / "data")
        self.link = Link(self.store, on_session=lambda s, d: self.her.connected(s, d),
                         on_ended=lambda s, d: self.her.ended(s, d), on_paired=lambda d: self.her.paired(d),
                         on_here=lambda msg: self.her.here_changed(msg),
                         on_pan=self.sync_pan_state, on_mail=self._mail_note)

    def _mail_note(self, note):
        self.mail_note = note

    async def open(self):
        self.her = Her(self.store.folder / "chat", list(self.store.devices.values()), store=self.store,
                       here=self.link.here, set_pan=self._request_pan)
        await self.link.start()
        self.her.start()

    async def close(self):
        await self.her.relay.stop()
        self.her.stop()
        self.link.stop()

    def _request_pan(self, enabled):
        if not self._pan_lock.locked():
            asyncio.create_task(self.set_pan_guard(enabled))

    def sync_pan_state(self, protected: bool | None) -> None:
        if self.her.bt_pan_protected != protected:
            self.her.bt_pan_protected = protected
            self.her._tell_all(self.her._state())

    async def set_pan_guard(self, enabled):
        async with self._pan_lock:
            ok, st = await asyncio.to_thread(bt_pan.set_protected, enabled)
            if ok:
                self.store.set(bt_pan_guard=enabled)
            self.sync_pan_state(st.protected if st.available else None)
            if not st.available:
                message = _MSG["pan_unavailable"]
            elif not ok:
                message = _MSG["pan_change_failed"]
            elif enabled:
                message = _MSG["pan_enabled"]
            else:
                message = _MSG["pan_disabled"]
            return dict(ok=ok, available=st.available, protected=st.protected, message=message)

    def phones(self) -> list[tuple[str, str]]:
        """Return ``(name, status_text)`` for currently connected phones."""
        her, out = self.her, []
        active = her.relay.active
        for phone in her.phones.values():
            if not phone.connected:
                continue
            parts = []
            if phone.usb_connected:
                parts.append(_MSG["kind_usb"])
            if phone.wireless:
                parts.append(_MSG["kind_wireless"])
            if phone.ble_connected:
                parts.append(_MSG["kind_bluetooth"])
            doing = _MSG["join_sep"].join(parts) + _MSG["connected_suffix"]
            if active is not None and active.wire.device is phone.device:
                kinds = {"usb": _MSG["kind_usb"], "wireless": _MSG["kind_wireless"], "bluetooth": _MSG["kind_bluetooth"]}
                doing += _MSG["relaying_fmt"].format(kind=kinds[active.kind])
            elif her.call is not None and her.call.phone is phone:
                doing += _MSG["in_call_suffix"]
            out.append((phone.device.name, doing))
        return out

    # -- Settings and pairing management --
    def forget(self, dev: bytes) -> None:
        for session, device in list(self.link.sessions.values()):
            if device.dev == dev:
                session.hang_up()
        if dev in self.store.devices:
            self.her.forget(self.store.devices[dev])
        self.store.forget(dev)

    def here(self) -> dict:
        return self.link.here()

    def update_settings(self, /, **values):
        types = dict(relay_endpoint=str, relay_bluetooth=bool, relay_remote=bool,
                     find=str, mapped_ipv4=str, starts_with_windows=bool)
        if any(type(v) is not types.get(k) for k, v in values.items()):
            raise ValueError(_MSG["bad_setting"])
        if "find" in values and values["find"] not in FIND:
            raise ValueError(_MSG["bad_find"])
        if "mapped_ipv4" in values:
            value = values["mapped_ipv4"].strip()
            if value:
                try:
                    ip, port = value.split(":")
                    address = ipaddress.IPv4Address(ip)
                    if (not address.is_global or address.is_multicast or not port.isdecimal()
                            or not 0 < int(port) <= 65535):
                        raise ValueError
                    value = f"{ip}:{int(port)}"
                except ValueError:
                    raise ValueError(_MSG["bad_mapped_ipv4"]) from None
            values["mapped_ipv4"] = value
        if "starts_with_windows" in values:
            self.set_start_with_windows(values.pop("starts_with_windows"))
        if values:
            self.store.set(**values)
        if "find" in values or "mapped_ipv4" in values:
            self.her._tell_all(self.link.here())

    async def test_mail(self, config):
        ok = await self.link.publish_mail(config)
        if ok:
            self.her.sync_mail()
        return ok

    @staticmethod
    def starts_with_windows() -> bool:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
                winreg.QueryValueEx(key, RUN_NAME)
                return True
        except OSError:
            return False

    def set_start_with_windows(self, on: bool) -> None:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
            if on:
                pythonw = Path(sys.executable).with_name("pythonw.exe")
                command = f'"{pythonw}" "{self.root / "main.py"}" --headless'
                winreg.SetValueEx(key, RUN_NAME, 0, winreg.REG_SZ, command)
            else:
                try:
                    winreg.DeleteValue(key, RUN_NAME)
                except FileNotFoundError:
                    pass
