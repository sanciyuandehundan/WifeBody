"""Single bridge between mobile app and desktop Wife (Add-on API): messaging, live calls, sleep audio, sensors, voiceprints, and transport arbitration."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soxr
from wife_addon import Client, WifeError

from .chat import Outbox, item_id, now_ms
from .crypto import b64, unb64
from .mail_beacon import infer_imap_host
from .relay import Relay
from .relay_wire import BLE, USB, metadata
from .session import Session
from .store import Device
from .voice import TAIL, MicIn, VoiceOut, encode_her, her_recording, his_recording, wav

logger = logging.getLogger("mobile.her")
_MSG = json.loads(Path(__file__).with_name("messages.json").read_text(encoding="utf-8"))["her"]

ADDON_ID = "wife-mobile"
TOPICS = ["reply.delta", "reply.final", "reply.clause_end", "reply.cancel", "reply.audio_done",
          "presence", "share", "message", "character.changed", "sensory_gates", "sleep.state", "ui_lang.changed"]
TURN_SECONDS = 130
MISSING_VOICE_SECONDS = 45.0
# Normally finalized immediately by reply.audio_done; fallback leaves room for CPU synthesis of the next clause.
TURN_VOICE_TAIL_SECONDS = 30.0
BLE_RETURN_AWAY_SECONDS = 900.0
BLE_RETURN_COOLDOWN_SECONDS = 300.0
# Location context written into the attached-app section of her input.
ON_PHONE = {_MSG["loc_key"]: _MSG["loc_on_phone"]}
OUT = {_MSG["loc_key"]: _MSG["loc_out"]}
REACHABLE = {_MSG["loc_key"]: _MSG["loc_reachable"]}


@dataclass
class Phone:
    device: Device
    outbox: Outbox
    usb: USB | None = None
    session: Session | None = None
    bluetooth: BLE | None = None
    supports_mail: bool = False
    pending_mail_sync: bool = False
    app: str = "standby"                      # hello: open (foreground), standby (background), fetch (iOS wake)
    talked: list = field(default_factory=list)
    resume_on_pop: bool = False
    # Reuse only transcripts recognized and confirmed locally; ignore transcripts attached by the client.
    transcribed: dict[str, str] = field(default_factory=dict)
    delayed: set[str] = field(default_factory=set)
    sleep: bool = False
    voice_replies: bool = False
    device_state: bool = False
    avatar_id: str | None = None  # Only known after hello which image the phone already caches
    ble_waiting: str | None = None
    ble_connected_at: float | None = None
    ble_disconnected_at: float | None = None
    ble_return_reported_at: float = 0.0

    @property
    def usb_connected(self) -> bool:
        return self.usb is not None and not self.usb.closed and self.usb.session

    @property
    def wireless(self) -> bool:
        # Receiving offer only proves uplink reachability; keep BLE receipts until first encrypted packet arrives.
        return self.session is not None and not self.session.closed and self.session.got["pkg"] > 0

    @property
    def ble_connected(self) -> bool:
        return self.bluetooth is not None and not self.bluetooth.closed

    @property
    def connected(self) -> bool:
        return self.usb_connected or self.wireless or self.ble_connected

    def send(self, message: dict) -> bool:
        """Strictly follow priority: USB > Wi-Fi/BT PAN (wireless) > BLE."""
        if self.usb_connected and self.usb.message(message):
            return True
        # With UDP only, still pre-send post-handshake state and pairing config via the reliable queue.
        if self.wireless or (not self.ble_connected and self.session is not None and not self.session.closed):
            self.session.message(message)
            return True
        return self.ble_connected and self.bluetooth.message(message)


@dataclass
class Call:
    phone: Phone
    near: bool
    voice: VoiceOut
    mic: MicIn = field(default_factory=MicIn)
    speaking: set[int] = field(default_factory=set)
    heard: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=100))
    tasks: list = field(default_factory=list)


@dataclass
class Bed:
    phone: Phone
    voice: VoiceOut
    task: asyncio.Task | None
    stream: int | None = None
    answers: int = 0
    tail_until: float = 0.


@dataclass
class _TurnVoice:
    item: dict | None
    phones: list[Phone]
    pcm: bytearray = field(default_factory=bytearray)
    rate: int = 0
    channels: int = 0
    relay_phone: bytes | None = None
    last_stream_id: int | None = None
    missing_handle: asyncio.TimerHandle | None = None
    flush_handle: asyncio.TimerHandle | None = None
    emotion: str | None = None
    received_audio: bool = False
    audio_done: bool = False
    sent_bytes: int = 0
    sending: asyncio.Task | None = None


@dataclass
class _TurnText:
    """One text output shared across a turn; stores markers and display text while audio uses _TurnVoice."""
    first: str = ""
    follow: str = ""
    final: str = ""
    voice_allowed: bool = True
    subtitle_unavailable: bool = False
    saved: bool = False
    cancelled: bool = False
    waiting: Callable[[], None] | None = None

    def observe(self, body: dict, final: bool) -> str:
        text = str(body.get("text") or "")
        if body.get("follow_beat"):
            if not final:
                self.follow = text
            elif self.first and self.follow and text in (self.first, self.follow):
                text = self.first + "\n" + self.follow
        elif text:
            self.first = text
        if final:
            self.final = text
            self.voice_allowed = body.get("voice_allowed") is not False
            self.subtitle_unavailable = bool(body.get("subtitle_unavailable"))
        return text


class Her:
    def __init__(self, folder: Path, devices=(), *, store=None, here=None, set_pan=None) -> None:
        """Initialize an outbox per paired phone at startup so offline messages wait until reconnection."""
        self.folder = folder
        self.loop = asyncio.get_running_loop()
        self.client: Client | None = None
        self.name, self.awake, self.away, self.voiceprints = "", None, False, 0
        self.character = ""
        self.character_activation_epoch: int | None = None
        self.ui_lang = ""
        self._role_revision = 0
        self.avatar_id = ""
        self.avatar: dict | None = None
        self._avatar_retry = 0.
        self._avatar_task: asyncio.Task | None = None
        self.set_pan = set_pan
        self.store = store
        self.here = here
        self.phones: dict[bytes, Phone] = {}
        self.call: Call | None = None
        self.bed: Bed | None = None
        self.sleep_supported = False
        self.gates: dict[str, bool] | None = None
        self.bt_pan_protected: bool | None = None
        self._asking: Phone | None = None
        self._answer_lock = asyncio.Lock()
        self._cues: dict[int, dict] = {}
        self._streams: dict[int, dict] = {}
        self._stream_turns: dict[int, int] = {}
        # Each beat may end its own audio stream; clear speaking state only when turn end and drain both finish.
        self._call_turns: dict[int, asyncio.TimerHandle | None] = {}
        self._turns: dict[int, _TurnVoice] = {}
        self._texts: OrderedDict[tuple[str, int], _TurnText] = OrderedDict()
        self._connection: asyncio.Task | None = None
        self._poll: asyncio.Task | None = None
        self._voice_tasks: dict[asyncio.Task, int | None] = {}
        self._waiting_state: dict[bytes, Phone] = {}
        self._subscription_lock = asyncio.Lock()
        self.relay = None if store is None else Relay(
            lambda: store.devices, store.settings,
            self._relay_request, self._relay_result,
            on_usb=self._usb, on_bluetooth=self._bluetooth, on_message=self._wire_message,
        )
        for device in devices:
            self._phone(device)

    def paired(self, device: Device) -> None:
        phone = self._phone(device)
        if self._resolved_mail_config() is not None:
            phone.pending_mail_sync = True
            if phone.connected:
                self._push_paired_mail(phone)
        if self._connection is not None and self.awake:
            asyncio.create_task(self._refresh_voiceprints())

    def start(self) -> None:
        self._connection = asyncio.create_task(self._connect())
        if self.relay is not None:
            self.relay.start()

    def stop(self) -> None:
        self._drop_bed(stop_source=False)
        self._end_call()
        if self._connection is not None:
            self._connection.cancel()
        if self._poll is not None:
            self._poll.cancel()
        if self._avatar_task is not None:
            self._avatar_task.cancel()
        self._drop_pending_voice()
        if self.client is not None:
            self.client.close()

    def _track_voice(self, turn, task: asyncio.Task) -> None:
        self._voice_tasks[task] = turn
        task.add_done_callback(self._voice_tasks.pop)

    def _text_for(self, session: str, turn: int | None) -> _TurnText:
        if not turn:
            return _TurnText()
        key = (session, turn)
        if key not in self._texts:
            if len(self._texts) >= 128:
                self._texts.popitem(last=False)
            self._texts[key] = _TurnText()
        return self._texts[key]

    def _cancelled(self, turn: int | None) -> bool:
        return turn is not None and any(state.cancelled for (_, owner), state in self._texts.items() if turn == owner)

    def _drop_pending_voice(self, turn=None) -> None:
        if turn is not None:
            self._text_for("", turn).cancelled = True
        else:
            # Cancel the turn even when audio arrives before subtitles so later segments cannot restart playback.
            for owner in (set(self._stream_turns.values()) | set(self._turns) | set(self._call_turns)
                          | {s.get("turn") for s in self._streams.values()}):
                self._text_for("", owner).cancelled = True
        for (_, owner), state in self._texts.items():
            if turn is None or owner == turn:
                state.cancelled = True
                state.waiting = None
        for task, owner in list(self._voice_tasks.items()):
            if turn is None or turn == owner:
                task.cancel()
        for key in list(self._turns) if turn is None else [turn]:
            self._cancel_turn_voice(key)
        if turn is None:
            self._cues.clear()
        else:
            self._cues.pop(turn, None)
        for sid, stream in list(self._streams.items()):
            owner = stream.get("turn")
            if owner is not None and (turn is None or owner == turn):
                self._audio_end(sid, False)
        # Unplayed portions already queued for a live call can still be cancelled.
        for sid, owner in list(self._stream_turns.items()):
            if turn is None or owner == turn:
                for output in (self.call, self.bed):
                    if output is not None and sid in output.voice.pending:
                        output.voice.cancel(sid)
                del self._stream_turns[sid]
                self._finished(sid, False, turn_id=owner)
                self._call_speech_done(owner, ended=True)
        # Even with no pending stream between beats, cancel must finalize the turn immediately.
        for owner in list(self._call_turns):
            if turn is None or owner == turn:
                self._call_speech_done(owner, ended=True)

    def _discard_output(self, voice: VoiceOut) -> None:
        for sid in list(voice.pending):
            stream = self._streams.pop(sid, {})
            owner = self._stream_turns.pop(sid, stream.get("turn"))
            voice.cancel(sid)
            self._finished(sid, False, turn_id=owner)

    # -- Phone connection lifecycle (USB / wireless / BLE) --
    def connected(self, session: Session, device: Device) -> None:
        phone = self._phone(device)
        phone.session = session
        session.on_message = lambda message: self._message(phone, message)
        session.on_audio = lambda seq, frame: self._audio(phone, seq, frame)
        if self.relay is not None:
            session.on_relay = lambda data: self.relay.wireless(phone, data)
        self._request_state(phone)
        self._push_paired_mail(phone)

    def _now(self) -> float:
        return time.time()

    def _usb(self, wire: USB, on: bool) -> None:
        if on:
            phone = self._phone(wire.device)
            phone.usb = wire
            phone.ble_waiting = None
            phone.ble_disconnected_at = None
            self._request_state(phone)
            self._push_paired_mail(phone)
            if self.here is not None:
                wire.message(self.here())
            self._send_waiting(phone)
        else:
            phone = self.phones.get(wire.device.dev)
            if phone is not None and phone.usb is wire:
                phone.usb = None
                self._listen()

    def _bluetooth(self, wire: BLE, on: bool) -> None:
        if on:
            phone = self._phone(wire.device)
            now = self._now()
            disconnected_at = phone.ble_disconnected_at
            phone.bluetooth = wire
            phone.ble_connected_at = now
            phone.ble_disconnected_at = None
            phone.ble_waiting = None
            if (not phone.usb_connected and disconnected_at is not None and phone.device_state
                    and self.awake and self.gates and self.gates.get("device_state")):
                elapsed_s = now - disconnected_at
                if (elapsed_s >= BLE_RETURN_AWAY_SECONDS
                        and now - phone.ble_return_reported_at >= BLE_RETURN_COOLDOWN_SECONDS):
                    phone.ble_return_reported_at = now
                    away_minutes = max(1, round(elapsed_s / 60.0))
                    asyncio.create_task(self._emit_ble_returned_room(phone, away_minutes, ts=now))
            if not phone.usb_connected and not phone.wireless:
                self._request_state(phone)
                self._push_paired_mail(phone)
                if self.here is not None:
                    wire.message(self.here())
        else:
            phone = self.phones.get(wire.device.dev)
            if phone is not None and phone.bluetooth is wire:
                phone.bluetooth = None
                phone.ble_waiting = None
                phone.ble_disconnected_at = None if phone.usb_connected else self._now()
                self._listen()

    async def _emit_ble_returned_room(self, phone: Phone, away_minutes: int, *, ts: float) -> None:
        if self.client is None:
            return
        try:
            body = {
                "session": phone.device.dev.hex(),
                "ts": float(ts),
                "ble_returned_room": {"away_minutes": int(away_minutes)},
            }
            await asyncio.to_thread(self.client.request, "mobile.life_state", body, timeout=5)
        except (WifeError, OSError, TimeoutError, ValueError, TypeError) as exc:
            logger.debug(_MSG["ble_return_failed"], exc)

    def _wire_message(self, wire: USB | BLE, message: dict) -> None:
        phone = self.phones.get(wire.device.dev)
        if phone is None:
            return
        if isinstance(wire, USB) and phone.usb is wire:
            self._message(phone, message, usb=True)
        elif isinstance(wire, BLE) and phone.bluetooth is wire:
            self._message(phone, message, bluetooth=True)

    def here_changed(self, message: dict) -> None:
        for phone in self.phones.values():
            if (phone.usb_connected or phone.ble_connected) and not phone.wireless:
                phone.send(message)

    def ended(self, session: Session, device: Device) -> None:
        if self.relay is not None:
            self.relay.ended(session)
        phone = self.phones.get(device.dev)
        if phone is not None and phone.session is session:
            phone.session = None
            if self.bed is not None and self.bed.phone is phone:
                self._drop_bed()
            if self.call is not None and self.call.phone is phone:
                self._end_call()
            self._listen()

    def forget(self, device: Device) -> None:
        if self.relay is not None:
            self.relay.forget(device)
        self.phones.pop(device.dev, None)

    def _phone(self, device: Device) -> Phone:
        if device.dev not in self.phones:
            self.phones[device.dev] = Phone(device, Outbox(self.folder / device.dev.hex()))
        phone = self.phones[device.dev]
        if not phone.connected:
            phone.avatar_id = None
        return phone

    _DEFAULT_DENY_GATES = {
        "camera": False,
        "heart_rate": False,
        "health_sleep": False,
        "motion_activity": False,
        "device_state": False,
        "location": False,
    }

    def _state(self) -> dict:
        state = {"type": "state", "name": self.name, "character": self.character,
                 "awake": bool(self.awake), "away": self.away,
                 "avatar_id": self.avatar_id, "voiceprint": self.voiceprints, "sleep": self.sleep_supported}
        state["gates"] = dict(self.gates) if (self.awake and self.gates is not None) else dict(self._DEFAULT_DENY_GATES)
        if self.ui_lang:
            state["ui_lang"] = self.ui_lang
        if self.bt_pan_protected is not None:
            state["bt_pan_protected"] = self.bt_pan_protected
        return state

    def _role(self) -> dict:
        role = {"her": self.name, "character": self.character}
        if self.character_activation_epoch is not None:
            role["character_activation_epoch"] = self.character_activation_epoch
        return role

    def _matches_role(self, item: dict) -> bool:
        if not self.character:
            return False
        if "character_activation_epoch" in item and self.character_activation_epoch is not None:
            if item["character_activation_epoch"] != self.character_activation_epoch:
                return False
        target = item.get("character")
        return isinstance(target, str) and bool(target.strip()) and target == self.character

    def _tell_all(self, message: dict) -> None:
        for phone in self.phones.values():
            phone.send(message)

    # -- Mobile uplink message dispatch --
    def _resolved_mail_config(self) -> dict | None:
        if not self.store or not (raw := self.store.mail_config):
            return None
        config = dict(raw)
        user = str(config.get("user") or "").strip()
        host = str(config.get("host") or "").strip()
        port = config.get("port")
        if not host and user:
            inferred = infer_imap_host(user)
            if inferred is not None:
                host, inferred_port = inferred
                if port is None:
                    port = inferred_port
        if not host or not user or not config.get("password"):
            return None
        config["host"] = host
        config["port"] = int(993 if port is None else port)
        config["user"] = user
        return config

    def _push_paired_mail(self, phone: Phone) -> bool:
        if not phone.pending_mail_sync:
            return False
        if not self.store or phone.device.dev not in self.store.devices:
            return False
        config = self._resolved_mail_config()
        if config is None:
            phone.pending_mail_sync = False
            return False
        if phone.send({"type": "mail_cfg", **config, "force": False}):
            phone.supports_mail = True
            phone.pending_mail_sync = False
            return True
        return False

    def sync_mail(self, phone: Phone | None = None) -> int:
        if not self.store or self.store.find != "mail" or not (config := self._resolved_mail_config()):
            return 0
        targets = [phone] if phone else self.phones.values()
        sent = 0
        for p in targets:
            if p.connected and p.supports_mail and p.device.dev in self.store.devices:
                if p.send({"type": "mail_cfg", **config, "force": phone is None}):
                    p.pending_mail_sync = False
                    sent += 1
        return sent

    def _message(self, phone: Phone, message: dict, *, usb: bool = False, bluetooth: bool = False) -> None:
        kind = message.get("type")
        if bluetooth and kind in ("relay", "relay-record", "pace", "call"):
            if kind == "call" and message.get("on"):
                phone.send({"type": "call", "note": _MSG["call_needs_wifi"]})
            return
        if usb and kind in ("pace", "call") and not phone.wireless:
            if kind == "call" and message.get("on"):
                phone.send({"type": "call", "note": _MSG["call_needs_wifi_short"]})
            return
        if kind == "bt-pan" and self.set_pan and isinstance(message.get("on"), bool):
            if self.bt_pan_protected is not None and message["on"] != self.bt_pan_protected:
                self.set_pan(message["on"])
        elif self.relay is not None and kind == "relay-retry":
            self.relay.retry()
        elif self.relay is not None and kind == "relay":
            self.relay.listen(phone, message.get("on") is True)
        elif self.relay is not None and kind == "relay-record" and isinstance(message.get("data"), str):
            try:
                data = unb64(message["data"])
            except ValueError:
                return
            self.relay.wireless(phone, data)
        elif kind == "hello":
            if bluetooth and (phone.usb_connected or phone.wireless):
                return
            phone.supports_mail = isinstance(message.get("need_mail"), bool)
            if message.get("need_mail") is True:
                self.sync_mail(phone)
            if self.here:
                phone.send(self.here())
            phone.app = str(message.get("app") or "open")
            phone.sleep = bool(message.get("sleep"))
            phone.voice_replies = message.get("voice_replies") is True
            phone.device_state = message.get("device_state") is True
            phone.avatar_id = message.get("avatar_id") or ""
            self._request_state(phone)
            self._send_waiting(phone)
            self._resume_incoming(phone)
            self._listen()
        elif kind == "state":
            phone.avatar_id = message.get("avatar_id") or ""
            self._request_state(phone)
        elif kind == "prefs":
            phone.voice_replies = message.get("voice_replies") is True
            phone.device_state = message.get("device_state") is True
            self._listen()
        elif kind == "pace" and phone.session is not None:
            phone.session.ping_every = float(message.get("ping") or 5)
        elif kind == "got":
            ids = [e for e in (message.get("ids") or []) if isinstance(e, dict) and e.get("id") and e.get("rev") is not None]
            phone.outbox.got(ids)
            acked_ids = [e["id"] for e in ids]
            if phone.ble_waiting in acked_ids:
                phone.ble_waiting = None
                if phone.ble_connected and not phone.usb_connected and not phone.wireless:
                    self._send_waiting(phone)
        elif kind in ("say", "voice", "photo"):
            msg_id = message.get("id")
            char_id = message.get("character")
            if not (isinstance(msg_id, str) and msg_id.strip() and isinstance(char_id, str) and char_id.strip()):
                return
            if self._connection is not None:
                self._refresh().add_done_callback(lambda _: self._enqueue(phone, message))
            else:
                self._enqueue(phone, message)
        elif kind == "call":
            on, near = bool(message.get("on")), bool(message.get("near", True))
            if on and self.call is not None and self.call.phone is phone:
                self.call.near = near
            elif on:
                self._end_call()
                self._drop_bed()
                self._start_call(phone, near)
            elif self.call is not None and self.call.phone is phone:
                self._end_call()
            self._listen()
        elif kind == "sleep" and phone.sleep:
            asyncio.create_task(self._sleep(phone, on=bool(message.get("on"))))
        elif kind == "enroll":
            asyncio.create_task(self._enroll(phone, message))
        elif kind == "camera_frame":
            asyncio.create_task(self._camera_frame(phone, {**message, "character": self.character}))
        elif kind == "biometrics":
            asyncio.create_task(self._biometrics(phone, {**message, "character": self.character}))
        elif kind == "health":
            asyncio.create_task(self._health(phone, {**message, "character": self.character}))
        elif kind == "life_state":
            asyncio.create_task(self._life_state(phone, {**message, "character": self.character}))

    def _enqueue(self, phone: Phone, message: dict) -> None:
        msg_id = message.get("id")
        char_id = message.get("character")
        if not (isinstance(msg_id, str) and msg_id.strip() and isinstance(char_id, str) and char_id.strip()):
            return
        if phone.outbox.seen(msg_id) or any(item["id"] == msg_id for item in phone.talked):
            self._receipt(phone, message)
        elif self.awake and self._matches_role(message):
            item = {**message, "character": self.character, "her": self.name}
            try:
                added = phone.outbox.enqueue(item)
            except (OSError, ValueError) as exc:
                logger.warning(_MSG["msg_not_queued"], exc)
                return
            self._receipt(phone, message)
            if not added:
                self._resume_incoming(phone)
                return
            phone.talked.append(item)
            if len(phone.talked) == 1:
                asyncio.create_task(self._talk(phone))

    def _merge_incoming(self, phone: Phone) -> None:
        queued = {item["id"] for item in phone.talked}
        phone.talked.extend(item for item in phone.outbox.incoming()
                            if item["id"] not in queued and self._matches_role(item))

    def _resume_incoming(self, phone: Phone, *, switched: bool = False) -> None:
        if not self.awake:
            return
        if phone.talked:
            phone.resume_on_pop |= switched
            return
        self._merge_incoming(phone)
        if phone.talked:
            asyncio.create_task(self._talk(phone))

    async def _talk(self, phone: Phone) -> None:
        attempts = 0
        while phone.talked:
            item = phone.talked[0]
            try:
                if self._connection is not None:
                    await self._refresh()
                if self.client is not None and phone.outbox.seen(item["id"]):
                    self._got(phone, item)
                elif self.client is not None and self.awake and self._matches_role(item):
                    async with self._answer_lock:
                        if self.client is not None and self.awake and self._matches_role(item):
                            await self._answer(phone, item)
            except Exception as exc:
                is_transient = isinstance(exc, (OSError, TimeoutError)) or (
                    isinstance(exc, WifeError) and (exc.status >= 500 or exc.status == 0)
                )
                kinds = {"say": _MSG["kind_say"], "voice": _MSG["kind_voice"], "photo": _MSG["kind_photo"]}
                logger.warning(_MSG["deliver_failed"], kinds[item["type"]], exc)
                if is_transient and attempts < 2 and phone.connected:
                    await asyncio.sleep(min(4.0, 0.5 * (2 ** attempts)))
                    attempts += 1
                    continue
                if is_transient and item["id"] not in phone.delayed:
                    if phone.send({"type":"input_wait", "id":item["id"], "waiting":True,
                                   "reason":"stt" if item["type"] == "voice" and item["id"] not in phone.transcribed else "input", **self._item_role(item)}):
                        phone.delayed.add(item["id"])
                if isinstance(exc, WifeError) and exc.status in (400, 403, 413, 422):
                    # Rejected or invalid input must not be resubmitted automatically after reconnect or re-auth.
                    reason = {403: "forbidden", 413: "too_long"}.get(exc.status, "invalid")
                    phone.send({"type": "input_error", "id": item["id"], "reason": reason,
                                "message": str(exc), **self._item_role(item)})
                    self._got(phone, item)
            phone.talked.pop(0)
            if phone.resume_on_pop:
                phone.resume_on_pop = False
                if self.awake:
                    # Reuse the current consumer task rather than starting another or resubmitting the succeeded item.
                    self._merge_incoming(phone)
            attempts = 0

    @staticmethod
    def _got(phone: Phone, item: dict) -> None:
        phone.outbox.remember(item["id"])
        phone.transcribed.pop(item["id"], None)
        if item["id"] in phone.delayed:
            phone.delayed.discard(item["id"])
            phone.send({"type":"input_wait", "id":item["id"], "waiting":False, **Her._item_role(item)})

    @staticmethod
    def _receipt(phone: Phone, item: dict) -> None:
        phone.send({"type": "got", "ids": [item["id"]], **Her._item_role(item)})

    @staticmethod
    def _item_role(item: dict) -> dict:
        return {key: item[key] for key in ("her", "character") if key in item}

    async def _answer(self, phone: Phone, item: dict) -> None:
        client, kind = self.client, item["type"]
        if client is None or not self.awake or not self._matches_role(item):
            return
        role = self._role()
        if kind == "voice" and item["id"] in phone.transcribed:
            text = phone.transcribed[item["id"]]
        elif kind == "voice":
            heard = await asyncio.to_thread(client.request, "stt", {"speaker": "phone", "session": phone.device.dev.hex(),
                                            **self._recipient(role)},
                                            upload=wav(his_recording(item["opus"])), timeout=60)
            if self.client is not client or not self._matches_role(role):
                return
            reason = str(heard.get("reason") or "")
            if reason == "unavailable":
                raise WifeError(_MSG["asr_unavailable"], 503)
            his = heard.get("master") is True
            heard_text = str(heard.get("text") or "")
            if his and not heard_text:
                reason = "empty"
            phone.send({"type": "heard", "id": item["id"], "text": heard_text, "ok": his and bool(heard_text),
                        **({"reason": reason} if reason else {}), **self._item_role(item)})
            if not his or not heard_text:
                return self._got(phone, item)
            text = heard_text
            phone.transcribed[item["id"]] = text
        photo_bytes = None
        if kind == "photo":
            photo_bytes = unb64(item["jpeg"])
            text = _MSG["photo_prefix"] + str(item.get("text") or "")
        elif kind != "voice":
            text = str(item.get("text") or "").strip()
        if len(text) > 8000:
            raise WifeError(_MSG["msg_too_long"], 413)
        # Forward dialogue verbatim to host; device toggles require explicit boolean events.

        relayed = (self.relay is not None and getattr(self.relay, "active", None) is not None
                   and self.relay.active.wire.device is phone.device)
        bed = self.bed if self.bed is not None and self.bed.phone is phone else None
        bed_live = bed is not None
        wants_voice = bool(
            bed_live
            or kind == "voice"
            or item.get("voice")
            or (relayed and phone.voice_replies)
        )
        live = bed_live or (relayed and wants_voice)
        stream_pcm = live or (phone.connected and wants_voice)
        voiced = bool(stream_pcm)
        if bed_live:
            bed.answers += 1
        self._asking = phone
        t0 = time.monotonic()
        try:
            if stream_pcm:
                await self._resubscribe()
            if not self.awake or not self._matches_role(role) or self.client is not client:
                return
            payload = {
                "text": text, "msg_id": item["id"], "session": phone.device.dev.hex(),
                **({"t": item["t"]} if type(item.get("t")) is int and item["t"] > 0 else {}),
                **({"character": role["character"]} if role.get("character") else {}),
                **({"character_activation_epoch": role["character_activation_epoch"]}
                   if role.get("character_activation_epoch") is not None else {}),
                "input_type": kind if kind in ("voice", "photo") else "text",
                "present": live, "voice": voiced, "wait": True,
            }
            if kind == "photo":
                payload["about"] = _MSG["photo_about"]
                result = await asyncio.to_thread(
                    client.request, "mobile.photo", payload,
                    upload=photo_bytes, timeout=TURN_SECONDS,
                )
            else:
                result = await asyncio.to_thread(
                    client.request, "input", payload, timeout=TURN_SECONDS,
                )
        finally:
            self._asking = None
            if bed_live:
                bed.answers -= 1
                self._bed_idle(bed)
        rtt_ms = getattr(phone.session, "rtt_ms", None)
        logger.info(_MSG["reply_timing_log"], (time.monotonic() - t0) * 1000,
                    rtt_ms if rtt_ms is not None else "-")
        if not result.get("accepted"):
            raise WifeError(_MSG["host_busy"], 503)
        self._got(phone, item)
        if self.client is not client or not self._matches_role(role):
            return
        if "sleep_active" in result:
            self._sleep_state({"session": phone.device.dev.hex(), "active": result["sleep_active"]})
            if self.bed is not None and self.bed.phone is phone:
                live = voiced = True
        turn_id = result.get("turn_id")
        state = self._text_for(phone.device.dev.hex(), turn_id)

        def deliver():
            state.waiting = None
            if state.saved or self.client is not client or not self._matches_role(role):
                return
            cancelled = state.cancelled or result.get("cancelled") or self._cancelled(turn_id)
            reply = state.final
            if not cancelled and (not reply or (state.subtitle_unavailable and result.get("subtitle_unavailable") is False)):
                reply = str(result.get("reply") or "").strip() or reply
            if not reply:
                return
            allowed = not cancelled and state.voice_allowed and result.get("voice_allowed") is not False
            self._post_answer(phone, role, reply, turn_id, result.get("emotion"), allowed and voiced)
            state.saved = True

        # Wait and final share one display text; let already-arrived subtitle callbacks run first if undeclared.
        if turn_id and not state.final and "subtitle_unavailable" not in result and result.get("voice_allowed") is not False:
            state.waiting = deliver
            self.loop.call_soon(deliver)
        else:
            deliver()

    def _post_answer(self, phone, role, reply, turn_id, emotion, voiced):
        if not voiced:
            self._cancel_turn_voice(turn_id)
            self._her([phone], reply, turn=turn_id, voiced=False, **role)
            return
        mine = self._her([phone], reply, turn=turn_id, voiced=True, **role)
        if turn_id is not None:
            if (entry := self._turns.get(turn_id)) is not None:
                entry.item, entry.phones, entry.emotion = mine, [phone], emotion
                if entry.missing_handle is not None:
                    entry.missing_handle.cancel()
                    entry.missing_handle = None
                if entry.audio_done and not self._recording(turn_id):
                    self._finish_turn_voice(turn_id)
                elif entry.received_audio and not self._recording(turn_id):
                    self._schedule_turn_flush(turn_id, entry, TURN_VOICE_TAIL_SECONDS)
            else:
                entry = _TurnVoice(item=mine, phones=[phone], emotion=emotion)
                entry.missing_handle = self.loop.call_later(
                    MISSING_VOICE_SECONDS, self._missing_voice, turn_id, emotion
                )
                self._turns[turn_id] = entry

    async def _sleep(self, phone, **request):
        client = self.client
        if not phone.connected or not self.awake or not self.sleep_supported or client is None:
            if "on" in request:
                phone.send({"type": "sleep", "on": False, "note": _MSG["sleep_need_awake"]})
            return {}
        if ((self.bed is not None and self.bed.phone is not phone)
                or (self.call is not None and self.call.phone is not phone)):
            if request.get("on"):
                phone.send({"type": "sleep", "on": False, "note": _MSG["sleep_other_phone"]})
            return {}
        relayed = self.relay is not None and self.relay.active is not None and self.relay.active.wire.device is phone.device
        if not phone.wireless and not relayed:
            if request.get("on"):
                phone.send({"type": "sleep", "on": False, "note": _MSG["sleep_need_relay"]})
            return {}
        session = phone.session
        try:
            state = await asyncio.to_thread(client.request, "mobile.sleep", {"session": phone.device.dev.hex(), **request})
        except (WifeError, OSError, TimeoutError) as exc:
            logger.info(_MSG["sleep_toggle_failed_log"], exc)
            if "on" in request:
                phone.send({"type": "sleep", "on": self.bed is not None and self.bed.phone is phone,
                            "note": _MSG["sleep_toggle_failed_note"]})
            return {}
        relayed = self.relay is not None and self.relay.active is not None and self.relay.active.wire.device is phone.device
        if state["active"] and phone.wireless and phone.session is session and not relayed:
            self._bed_for(phone)
        elif not state["enabled"] and request.get("on"):
            phone.send({"type": "sleep", "on": False, "note": _MSG["sleep_pc_audio_off"]})
        return state

    def _sleep_state(self, body: dict) -> None:
        # Accept only host-decided state; switching endpoint does not synthesize in-ear events.
        target = body.get("session")
        if not target or not self.sleep_supported:
            return
        phone = next((p for p in self.phones.values() if p.device.dev.hex() == target), None)
        if phone is None or (self.bed and self.bed.phone is not phone):
            return
        if not (body.get("active") or body.get("companion_active")):
            if self.bed is not None:
                self._drop_bed(stop_source=False)
            return
        if not (phone.sleep and phone.connected and phone.wireless) or (self.call and self.call.phone is not phone):
            return
        active = getattr(self.relay, "active", None)
        if active is None:
            self._bed_for(phone)

    def _bed_for(self, phone):
        if self.bed is None:
            if self.call is not None and self.call.phone is phone:
                voice, task = self.call.voice, None
            else:
                voice = VoiceOut(phone.session.audio, self._played, channels=2)
                task = asyncio.create_task(voice.run())
            self.bed = Bed(phone, voice, task)
            phone.send({"type": "sleep", "on": True})
            self._listen()
        return self.bed

    def _drop_bed(self, *, stop_source=True):
        bed, self.bed = self.bed, None
        if bed is None:
            return
        if bed.task is not None:
            bed.task.cancel()
            self._discard_output(bed.voice)
        if bed.stream is not None:
            bed.voice.end_bed(bed.stream)
        bed.phone.send({"type": "sleep", "on": False})
        if stop_source and self.client is not None:
            self.loop.run_in_executor(None, self.client.request, "mobile.sleep",
                                      {"session": bed.phone.device.dev.hex(), "on": False})
        self._listen()

    def _bed_idle(self, bed):
        def drained():
            if (self.bed is bed and bed.stream is None and not bed.voice.pending
                    and not bed.answers and self.loop.time() >= bed.tail_until):
                self._drop_bed(stop_source=False)
        self.loop.call_later(max(.35, bed.tail_until - self.loop.time() + .02), drained)

    def _her(self, phones: list[Phone], text: str, **role) -> dict:
        item = {"type": "her", "id": item_id(), "t": now_ms(), "rev": 1, "text": text, **role}
        self._keep(item, phones)
        return item

    def _keep(self, item: dict, phones: list[Phone], *, relay_phone=None, stream_id=None) -> None:
        item.setdefault("her", self.name)
        item.setdefault("character", self.character)
        for phone in phones:
            message = {**item, "relay_stream": stream_id} if phone.device.dev == relay_phone else item.copy()
            phone.outbox.put(message)
            phone.send(message)

    def _spawn_voice(self, item, phones, emotion, turn=None) -> None:
        task = asyncio.create_task(self._voice(item, phones, emotion, turn))
        self._track_voice(turn, task)

    @staticmethod
    def _voice_failed(item, phones):
        for phone in phones:
            phone.send({"type": "voice_failed", "turn": item.get("turn"), "id": item["id"]})

    async def _voice(self, item, phones, emotion, turn=None):
        if self.client is None or self.call is not None:
            self._voice_failed(item, phones)
            return
        client = self.client
        request_id = item_id()
        try:
            body = {"text": item["text"], "emotion": emotion, "request_id": request_id, "deadline": time.time() + 240}
            if turn is not None:
                body["turn_id"] = turn
            audio = await asyncio.to_thread(client.request, "tts", body, timeout=240)
            item["opus"], item["ms"] = await asyncio.to_thread(her_recording, audio.data)
            item["rev"] = int(item.get("rev", 1)) + 1
        except (asyncio.CancelledError, TimeoutError, WifeError) as exc:
            self._voice_failed(item, phones)
            if isinstance(exc, WifeError) and exc.status != 504:
                logger.warning(_MSG["voice_gen_failed"], exc)
                return
            try:
                await asyncio.to_thread(client.request, "tts.cancel", {"request_id": request_id}, timeout=2)
            except (OSError, WifeError):
                pass
            if isinstance(exc, asyncio.CancelledError):
                raise
            logger.warning(_MSG["voice_timeout"], request_id)
            return
        except (OSError, ValueError) as exc:
            self._voice_failed(item, phones)
            logger.warning(_MSG["voice_gen_failed"], exc)
            return
        if self.call is None and self.client is client and self._matches_role(item):
            await self._keep_voice(item, phones)

    async def _keep_voice(self, item, phones, relay_phone=None, stream_id=None):
        for phone in phones:
            message = {**item, "relay_stream": stream_id} if phone.device.dev == relay_phone else item.copy()
            usb = phone.usb if phone.usb_connected else None
            await asyncio.to_thread(phone.outbox.put, message)
            encoded = await asyncio.to_thread(metadata, message) if isinstance(usb, USB) else None
            if self.call is not None:
                return
            if encoded is not None and phone.usb is usb and usb.message_bytes(encoded):
                continue
            phone.send(message)

    @staticmethod
    def _send_waiting(phone: Phone) -> None:
        if phone.usb_connected or phone.wireless:
            for item in phone.outbox.waiting():
                phone.send(item)
        elif phone.ble_waiting is None:
            # Drain one message at a time on BLE-only links so voice backlogs cannot saturate GATT.
            for item in phone.outbox.waiting():
                if phone.send(item):
                    phone.ble_waiting = item["id"]
                    break

    def _voiceprint(self, action: str, upload: bytes | None = None) -> int:
        if self.client is None:
            raise OSError(_MSG["need_pc_connection"])
        result = self.client.request("voiceprint", {"action": action}, upload=upload, timeout=60)
        count = result.get("count") if isinstance(result, dict) else None
        if type(count) is not int or count < 0:
            raise ValueError(_MSG["voiceprint_unconfirmed"])
        return count

    async def _enroll(self, phone: Phone, message: dict) -> None:
        try:
            previous = self.voiceprints
            if message.get("clear"):
                count = await asyncio.to_thread(self._voiceprint, action="clear")
            else:
                if not isinstance(message.get("opus"), str) or not message["opus"]:
                    raise RuntimeError("validation:no_audio")
                pcm = his_recording(message["opus"])
                samples = np.frombuffer(pcm, dtype="<i2")
                if samples.size < 24000:
                    raise RuntimeError("too_short:min_1_5s")
                rms = float(np.sqrt(np.mean(samples.astype(np.float32) ** 2)))
                if rms < 40.0:
                    raise RuntimeError("no_voice:rms_too_low")
                count = await asyncio.to_thread(self._voiceprint, action="add", upload=wav(pcm))
            self.voiceprints = count
            phone.send({"type": "voiceprint", "count": self.voiceprints})
            if self.voiceprints != previous:
                self._tell_all(self._state())
        except Exception as exc:
            raw = str(exc)[:200]
            payload = {"type": "voiceprint", "count": self.voiceprints, "error": raw}
            for code in ("too_short", "no_voice", "validation"):
                if raw.startswith(code + ":"):
                    payload["error_code"] = code
                    break
            phone.send(payload)

    @staticmethod
    def _recipient(message: dict) -> dict:
        return {"character": message["character"]} if message.get("character") else {}

    async def _camera_frame(self, phone: Phone, message: dict) -> None:
        if self.client is None or not isinstance(message.get("jpeg"), str):
            return
        raw_ts = message.get("ts")
        trigger = message.get("trigger")
        facing = message.get("facing")
        if (isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, float))
                or not math.isfinite(raw_ts) or raw_ts <= 0):
            return
        if not (isinstance(trigger, str) and trigger.strip() and isinstance(facing, str) and facing.strip()):
            return
        try:
            jpeg = unb64(message["jpeg"])
            if not jpeg:
                return
            body = {
                "session": phone.device.dev.hex(),
                **self._recipient(message),
                "ts": float(raw_ts) / 1000.0,
                "trigger": trigger.strip(),
                "facing": facing.strip(),
            }
            await asyncio.to_thread(self.client.request, "mobile.camera", body, upload=jpeg, timeout=15)
        except (WifeError, OSError, TimeoutError, ValueError, TypeError) as exc:
            logger.debug(_MSG["camera_failed"], exc)

    async def _biometrics(self, phone: Phone, message: dict) -> None:
        if self.client is None:
            return
        source = message.get("source")
        trend = message.get("trend")
        quality = message.get("quality")
        raw_bpm = message.get("bpm")
        raw_base = message.get("baseline_bpm")
        raw_delta = message.get("delta_bpm")
        raw_ts_ms = message.get("ts_ms")
        if not (isinstance(source, str) and source.strip()
                and isinstance(trend, str) and trend.strip()
                and isinstance(quality, str) and quality.strip()):
            return
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in (raw_bpm, raw_base, raw_delta)):
            return
        if isinstance(raw_ts_ms, bool) or not isinstance(raw_ts_ms, int) or raw_ts_ms <= 0:
            return
        try:
            body = {
                "session": phone.device.dev.hex(),
                **self._recipient(message),
                "source": source.strip(),
                "bpm": float(raw_bpm),
                "baseline_bpm": float(raw_base),
                "delta_bpm": float(raw_delta),
                "trend": trend.strip(),
                "quality": quality.strip(),
                "timestamp": raw_ts_ms / 1000.0,
            }
            await asyncio.to_thread(self.client.request, "mobile.biometrics", body, timeout=5)
        except (WifeError, OSError, TimeoutError, ValueError, TypeError) as exc:
            logger.debug(_MSG["hr_failed"], exc)

    async def _health(self, phone: Phone, message: dict) -> None:
        if self.client is None:
            return
        try:
            body: dict = {"session": phone.device.dev.hex(), **self._recipient(message)}
            if message.get("ts") is not None:
                body["ts"] = float(message["ts"])
            has_section = False
            for key in ("sleep", "activity", "workout", "audio_exposure"):
                section = message.get(key)
                if isinstance(section, dict) and section:
                    body[key] = {k: v for k, v in section.items() if k != "avg_hr"}
                    has_section = True
            if not has_section:
                return
            result = await asyncio.to_thread(self.client.request, "mobile.health", body, timeout=5)
            sleep_sec = body.get("sleep")
            if (isinstance(sleep_sec, dict) and sleep_sec.get("night_key") and isinstance(result, dict)
                    and result.get("accepted") is True and result.get("sleep_accepted") == sleep_sec["night_key"]):
                phone.send({"type": "health_ack", "night_key": str(sleep_sec["night_key"]), "ok": True})
        except (WifeError, OSError, TimeoutError, ValueError, TypeError) as exc:
            logger.debug(_MSG["health_failed"], exc)

    @staticmethod
    def _parse_positive_int(value) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, (int, float)):
            if not math.isfinite(value):
                return None
            iv = int(round(value))
            return iv if iv > 0 else None
        return None

    @staticmethod
    def _sanitize_life_section(key: str, section: dict) -> dict:
        clean = dict(section)
        if key == "head" and "micro_motion" in clean:
            val = clean["micro_motion"]
            if isinstance(val, str) and val.strip():
                clean["micro_motion"] = val.strip()
            else:
                clean.pop("micro_motion", None)
        elif key == "device":
            for bkey in ("dark_room_screen", "single_earbud_off", "phone_above_face", "earbud_connected", "earbud_just_connected"):
                if bkey in clean and not isinstance(clean[bkey], bool):
                    clean.pop(bkey, None)
            if "charger_event" in clean:
                val = clean["charger_event"]
                if isinstance(val, str) and val.strip():
                    clean["charger_event"] = val.strip()
                else:
                    clean.pop("charger_event", None)
        elif key == "motion" and "stairs_climbed_floors" in clean:
            floors = Her._parse_positive_int(clean["stairs_climbed_floors"])
            if floors is not None:
                clean["stairs_climbed_floors"] = floors
            else:
                clean.pop("stairs_climbed_floors", None)
        return clean

    @staticmethod
    def _sanitize_location(section) -> dict | None:
        if not isinstance(section, dict):
            return None
        raw_lat = section.get("lat")
        raw_lon = section.get("lon")
        if (isinstance(raw_lat, bool) or isinstance(raw_lon, bool)
                or not isinstance(raw_lat, (int, float))
                or not isinstance(raw_lon, (int, float))):
            return None
        lat = float(raw_lat)
        lon = float(raw_lon)
        if not (math.isfinite(lat) and math.isfinite(lon)):
            return None
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            return None
        clean: dict = {"lat": lat, "lon": lon}
        for key in ("city", "district", "admin_area", "country", "source"):
            val = section.get(key)
            if isinstance(val, str):
                text = val.strip()[:64]
                if text:
                    clean[key] = text
        sample = section.get("sampled_at")
        if isinstance(sample, (float, int)) and not isinstance(sample, bool) and math.isfinite(sample):
            clean["sampled_at"] = sample
        elif "sampled_at" in section:
            return None
        raw_acc = section.get("accuracy_m")
        if not isinstance(raw_acc, bool) and isinstance(raw_acc, (int, float)):
            acc = float(raw_acc)
            if math.isfinite(acc) and acc > 0.0:
                clean["accuracy_m"] = acc
        return clean

    async def _life_state(self, phone: Phone, message: dict) -> None:
        if self.client is None or not isinstance(message, dict):
            return
        try:
            body: dict = {"session": phone.device.dev.hex(), **self._recipient(message)}
            raw_ts = message.get("ts")
            if raw_ts is not None and not isinstance(raw_ts, bool):
                try:
                    ts_val = float(raw_ts)
                    if math.isfinite(ts_val):
                        body["ts"] = ts_val
                except (ValueError, TypeError):
                    pass
            has_section = False
            for key in ("network", "motion", "head", "device"):
                section = message.get(key)
                if isinstance(section, dict) and section:
                    cleaned = self._sanitize_life_section(key, section)
                    if cleaned:
                        body[key] = cleaned
                        has_section = True
            br = message.get("ble_returned_room")
            if isinstance(br, dict):
                away_m = self._parse_positive_int(br.get("away_minutes"))
                if away_m is not None:
                    body["ble_returned_room"] = {"away_minutes": away_m}
                    has_section = True
            loc = self._sanitize_location(message.get("location"))
            if loc is not None:
                body["location"] = loc
                has_section = True
            if not has_section:
                return
            await asyncio.to_thread(self.client.request, "mobile.life_state", body, timeout=5)
        except (WifeError, OSError, TimeoutError, ValueError, TypeError) as exc:
            logger.debug(_MSG["life_failed"], exc)

    # -- Live call: phone acts as his mic and her speaker --
    def _start_call(self, phone: Phone, near: bool) -> None:
        call = self.call = Call(phone, near, VoiceOut(phone.session.audio, self._played, channels=2))
        call.tasks = [asyncio.create_task(call.voice.run()), asyncio.create_task(self._microphone(call))]
        logger.info(_MSG["call_started"], phone.device.name, _MSG["near_pc"] if near else _MSG["away_pc"])

    def _end_call(self) -> None:
        call, self.call = self.call, None
        if call is None:
            return
        for timeout in self._call_turns.values():
            if timeout is not None:
                timeout.cancel()
        self._call_turns.clear()
        if self.bed is not None and self.bed.phone is call.phone:
            self._drop_bed()
        for task in call.tasks:
            task.cancel()
        self._discard_output(call.voice)
        logger.info(_MSG["call_ended"], call.phone.device.name)

    def _audio(self, phone: Phone, seq: int, frame: bytes) -> None:
        call = self.call
        if call is not None and call.phone is phone:
            pcm = call.mic.frame(seq, frame)
            if pcm and not call.heard.full():
                call.heard.put_nowait(pcm)

    async def _microphone(self, call: Call) -> None:
        stream_id = (int(time.time() * 1000) & 0x7FFF_FFFF) or 1
        sent_any = False
        try:
            while self.call is call:
                pcm = await call.heard.get()
                client = self.client
                if client is None:
                    await asyncio.sleep(0.5)
                    continue
                try:
                    await asyncio.to_thread(client.send_uplink_audio, stream_id, pcm)
                    sent_any = True
                except (OSError, WifeError, TimeoutError) as exc:
                    logger.debug(_MSG["call_audio_up_failed"], exc)
                    await asyncio.sleep(1)
        finally:
            if sent_any and self.client is not None:
                try:
                    await asyncio.to_thread(self.client.send_uplink_audio, stream_id, b"")
                except Exception:
                    pass

    # -- Sync with desktop host Wife --
    def _request_state(self, phone):
        if self._connection is None:
            self._send_state(phone)
            return
        self._waiting_state[phone.device.dev] = phone
        self._refresh()

    def _send_state(self, phone):
        phone.send(self._state())
        self._send_avatar(phone)

    def _send_avatar(self, phone):
        if self.avatar and phone.avatar_id not in (None, self.avatar_id) and phone.send(self.avatar):
            phone.avatar_id = self.avatar_id

    def _refresh(self):
        if self._poll is None or self._poll.done():
            self._poll = asyncio.create_task(self._poll_health())
        return self._poll

    async def _connect(self) -> None:
        while True:
            await self._refresh()
            await asyncio.sleep(10)

    async def _poll_health(self):
        before = self._state()
        revision = self._role_revision
        try:
            health = await asyncio.to_thread(self._subscribe if self.client is None else self.client.health)
        except Exception as exc:
            if revision != self._role_revision:
                return
            if self.awake is not False:
                self._drop_bed(stop_source=False)
                logger.info(_MSG["wife_not_awake"], exc)
                self.awake = False
                self.gates = None
            self._publish_state(before)
        else:
            if revision != self._role_revision:
                return  # Ignore stale in-flight health replies after a character switch.
            self._sync_health(health, before)
            if not before["awake"] and self.awake and self.phones:
                asyncio.create_task(self._refresh_voiceprints())

    def _character_changed(self, health) -> None:
        if not isinstance(health, dict) or not isinstance(health.get("character"), str) or not health["character"]:
            return
        self._role_revision += 1
        self._sync_health(health, self._state())

    @staticmethod
    def _normalize_ui_lang(raw) -> str:
        if not isinstance(raw, str):
            return ""
        return raw.strip()

    def _gates_changed(self, raw) -> None:
        """Push sensory gate updates (e.g. location) to connected phones immediately without waiting for polling."""
        if not isinstance(raw, dict):
            return
        before = self._state()
        self.gates = {key: raw.get(key) is True for key in self._DEFAULT_DENY_GATES}
        self._publish_state(before)

    def _ui_lang_changed(self, raw) -> None:
        """Push desktop UI language updates to connected phones immediately without waiting for polling."""
        if isinstance(raw, dict):
            ui_lang = self._normalize_ui_lang(raw.get("ui_lang"))
        elif isinstance(raw, str):
            ui_lang = self._normalize_ui_lang(raw)
        else:
            return
        if not ui_lang:
            return
        before = self._state()
        self.ui_lang = ui_lang
        self._publish_state(before)

    def _publish_state(self, before):
        targets = self.phones if self._state() != before else self._waiting_state
        for phone in targets.values():
            self._send_state(phone)
        self._waiting_state.clear()

    def _sync_health(self, health: dict, before: dict) -> None:
        character = str(health.get("character") or "")
        raw_epoch = health.get("character_activation_epoch")
        epoch = raw_epoch if isinstance(raw_epoch, int) and not isinstance(raw_epoch, bool) else None
        switched = self.character != character or (
            epoch is not None and self.character_activation_epoch is not None and epoch != self.character_activation_epoch
        )
        if switched:
            self._drop_pending_voice()
        self.name = health.get("name") or ""
        self.character = character
        if epoch is not None:
            self.character_activation_epoch = epoch
        self.sleep_supported = bool(health.get("mobile_sleep"))
        if "ui_lang" in health:
            ui_lang = self._normalize_ui_lang(health.get("ui_lang"))
            if ui_lang:
                self.ui_lang = ui_lang
        raw = health.get("sensory_gates")
        self.gates = {key: raw.get(key) is True for key in self._DEFAULT_DENY_GATES} if isinstance(raw, dict) else None
        self.awake = health.get("awake", True) is True
        if self.awake and not before.get("awake"):
            # A restarted host process may reuse turn IDs starting from 1.
            self._texts.clear()
        avatar_id = str(health.get("avatar_id") or "")
        if avatar_id != self.avatar_id:
            if self._avatar_task:
                self._avatar_task.cancel()
                self._avatar_task = None
            self.avatar_id, self.avatar, self._avatar_retry = avatar_id, None, 0.
        self._publish_state(before)
        # Host may recover on the same connection and role; successful health check resumes staged input.
        if self.awake:
            for phone in self.phones.values():
                self._resume_incoming(phone, switched=switched)
        if (self.client is not None and avatar_id and not self.avatar and self.loop.time() >= self._avatar_retry
                and (self._avatar_task is None or self._avatar_task.done())):
            self._avatar_task = asyncio.create_task(self._fetch_avatar(avatar_id))

    async def _fetch_avatar(self, avatar_id):
        try:
            image = await asyncio.to_thread(self.client.request, "avatar", {}, timeout=5)
            if isinstance(image, dict) and str(image.get("avatar_id")) == avatar_id and image.get("jpeg"):
                jpeg = base64.b64decode(image["jpeg"], validate=True)
                self.avatar = {"type": "avatar", "id": avatar_id, "jpeg": b64(jpeg)}
                for phone in self.phones.values():
                    if phone.device.dev not in self._waiting_state:
                        self._send_avatar(phone)
        except WifeError as exc:
            if exc.status == 404:
                self._avatar_retry = self.loop.time() + 30
            else:
                logger.debug(_MSG["avatar_unavailable"], exc)
        except (OSError, TimeoutError, ValueError, TypeError) as exc:
            logger.debug(_MSG["avatar_unavailable"], exc)

    def _subscribe(self) -> dict:
        binding = Path(__file__).resolve().parents[1] / "wife-binding.json"
        client = Client.from_binding(ADDON_ID, binding, timeout=10)
        later = self.loop.call_soon_threadsafe
        client.on("audio.start", lambda b: later(self._audio_start, b))
        client.on("audio.chunk", lambda b: later(self._audio_chunk, b["stream_id"], b["data"]))
        client.on("audio.end", lambda b: later(self._audio_end, b["stream_id"], True))
        client.on("audio.cancel", lambda b: later(self._audio_end, b["stream_id"], False))
        if self.relay is not None:
            client.on("relay.script", lambda b: later(self.relay.script, b))
        client.on("reply.clause_end", lambda b: later(self._clause_end, b))
        client.on("reply.delta", lambda b: later(self._reply, b, False))
        client.on("reply.final", lambda b: later(self._reply, b, True))
        client.on("reply.cancel", lambda b: later(self._cancel_reply, b.get("turn_id")))
        client.on("reply.audio_done", lambda b: later(self._speech_done, b.get("turn_id")))
        client.on("presence", lambda b: later(self._presence, bool(b.get("away"))))
        client.on("character.changed", lambda b: later(self._character_changed, b))
        client.on("sensory_gates", lambda b: later(self._gates_changed, b))
        client.on("ui_lang.changed", lambda b: later(self._ui_lang_changed, b))
        client.on("share", lambda b: later(self._share, b))
        client.on("message", lambda b: later(self._written, b))
        client.on("sleep.state", lambda b: later(self._sleep_state, b))
        try:
            client.subscribe(**self._subscription())
            health = client.health()
        except Exception:
            client.close()
            raise
        self.client = client
        return health

    async def _refresh_voiceprints(self) -> None:
        previous = self.voiceprints
        try:
            count = await asyncio.to_thread(self._voiceprint, "count")
            if self.voiceprints == previous and count != previous:
                self.voiceprints = count
                if self.awake:
                    self._tell_all(self._state())
        except (WifeError, OSError, ValueError) as exc:
            logger.info(_MSG["voiceprint_query_failed"], exc)

    def _subscription(self) -> dict:
        call, using = self.call, any(p.connected and p.app == "open" for p in self.phones.values())
        context = (None if call.near else OUT) if call else OUT if self.away and using else \
            REACHABLE if self.away else ON_PHONE if using else None
        relayed = self.relay is not None and getattr(self.relay, "active", None) is not None
        audio = call is not None or self.bed is not None or self.away or relayed
        record_at_desk = not audio and (
            self._asking is not None
            or any(p.connected and p.app == "open" and p.voice_replies for p in self.phones.values())
        )
        return {"topics": TOPICS, "audio": audio or record_at_desk, "audio_owner": audio, "context": context,
                "desktop_audio": record_at_desk, "mobile_call": call.phone.device.dev.hex() if call else ""}

    async def _resubscribe(self):
        async with self._subscription_lock:
            if self.client is not None:
                try:
                    await asyncio.to_thread(self.client.subscribe, **self._subscription())
                except (WifeError, OSError, TimeoutError) as exc:
                    logger.debug(_MSG["audio_route_update_failed"], exc)

    def _listen(self) -> None:
        if self.client is not None:
            asyncio.create_task(self._resubscribe())

    def _presence(self, away: bool) -> None:
        if away != self.away:
            self.away = away
            logger.info(_MSG["presence_changed"], _MSG["presence_left"] if away else _MSG["presence_returned"])
            self._listen()
            if away and self.here is not None:
                # Push fresh IPv6/DHT addresses to BLE/USB-only phones on departure so wireless reconnect starts immediately.
                self.here_changed(self.here())
            self._tell_all(self._state())

    def _reply(self, body: dict, final: bool) -> None:
        if body.get("character") and not self._matches_role(body):
            if self._connection is not None and self.client is not None:
                # Verify once with host after missed character events instead of inferring role from replies.
                client = self.client
                def after_refresh(task):
                    if (not task.cancelled() and self.client is client and self.awake
                            and self._matches_role(body)):
                        self._reply(body, final)
                self._refresh().add_done_callback(after_refresh)
            return
        turn = body.get("turn_id")
        mobile = body.get("source") == ADDON_ID
        target = None
        if mobile:
            if body.get("session"):
                target = next((p for p in self.phones.values() if p.device.dev.hex() == body["session"]), None)
            else:
                owner = self._turns.get(turn)
                target = (owner.phones[0] if owner and owner.phones else self._asking
                          or (self.call.phone if self.call else None))
            if target is None:
                return
        state = self._text_for(target.device.dev.hex() if target else "", turn)
        if state.saved or state.cancelled or self._cancelled(turn):
            return
        text = state.observe(body, final)
        if final and turn and body.get("delta") and not body.get("follow_beat") and "subtitle_unavailable" not in body:
            # Per-beat deltas and full text can arrive in the same batch; coalesce follow beats and final first.
            settled = body.copy()
            settled.pop("delta")
            self.loop.call_soon(self._reply, settled, True)
            return
        live = {"type": "reply", "turn": turn, "text": text, "final": final, "character": self.character}
        if "voiced" in body:
            live["voiced"] = bool(body["voiced"])
        if body.get("follow_beat"):
            live["follow_beat"] = True
            live["pause_ms"] = body.get("pause_ms")
        if body.get("subtitle_unavailable"):
            live["subtitle_unavailable"] = True
        if not final and live.get("voiced") and turn is not None:
            self._cues[turn] = {"type": "voice_cue", "turn": turn, "text": live["text"]}
            for sid, stream in self._streams.items():
                if stream.get("turn") == turn and stream.get("relay_phone"):
                    self._relay_cue(sid, turn, stream["relay_phone"])
                    break
        if target is not None:
            target.send(live)
            if final and text:
                if state.waiting:
                    state.waiting()
                elif self._asking is not target or body.get("proactive"):
                    voiced = state.voice_allowed and bool(live.get("voiced"))
                    if self.call is not None:
                        self._her([target], text, turn=turn, voiced=voiced)
                    else:
                        self._post_answer(target, self._role(), text, turn, body.get("emotion"), voiced)
                    state.saved = True
            return
        phones = [p for p in self.phones.values() if self.away or p.app == "open" and p.connected or
                  self.call is not None and self.call.phone is p]
        for phone in phones:
            phone.send(live)
        if final and phones and live["text"]:
            wants_voice = [] if body.get("voice_allowed") is False else [
                p for p in phones if self.away or p.voice_replies
            ]
            item = self._her(phones, live["text"], turn=live["turn"], voiced=bool(wants_voice))
            state.saved = True
            turn, emotion = body.get("turn_id"), body.get("emotion")
            if self.call is not None or not wants_voice:
                self._cancel_turn_voice(turn)
                return
            if (entry := self._turns.get(turn)) is not None and entry.item is None:
                entry.item, entry.phones = item, wants_voice
                if entry.audio_done and not self._recording(turn):
                    self._finish_turn_voice(turn)
                elif entry.received_audio and not self._recording(turn):
                    self._schedule_turn_flush(turn, entry, TURN_VOICE_TAIL_SECONDS)
            elif self._recording(turn) or body.get("voiced", self.away):
                self._cancel_turn_voice(turn)
                entry = _TurnVoice(item=item, phones=wants_voice, emotion=emotion)
                entry.missing_handle = self.loop.call_later(
                    MISSING_VOICE_SECONDS, self._missing_voice, turn, emotion
                )
                self._turns[turn] = entry
            else:
                self._spawn_voice(item, wants_voice, emotion, turn)

    def _clause_end(self, body: dict) -> None:
        turn = body.get("turn_id")
        entry = self._turns.get(turn)
        if not entry or self.call or self.bed or entry.relay_phone or not body.get("ok"):
            return
        phones = entry.phones or ([self._asking] if self._asking else list(self.phones.values()))
        targets = [p for p in phones if p.app == "open" and p.voice_replies and (p.wireless or p.usb_connected)]
        if not targets or entry.sent_bytes >= len(entry.pcm):
            return
        pcm = bytes(entry.pcm[entry.sent_bytes:])
        entry.sent_bytes = len(entry.pcm)
        previous = entry.sending
        rate, channels = entry.rate, entry.channels
        message = {"type": "voice_part", "turn": turn, "text": body.get("text", ""),
                   "part": entry.sent_bytes, **self._role()}

        async def send():
            if previous:
                await previous
            try:
                opus, _ = await asyncio.to_thread(encode_her, np.frombuffer(pcm, np.int16), rate, channels)
            except Exception as exc:
                logger.warning(_MSG["clause_encode_failed"], exc)
                return
            for p in targets:
                if p.voice_replies and (p.usb_connected or p.wireless) and not self.call and not self.bed:
                    p.send({**message, "opus": opus})

        entry.sending = asyncio.create_task(send())
        self._track_voice(turn, entry.sending)

    def _recording(self, turn):
        return any("pcm" in stream and stream["turn"] == turn for stream in self._streams.values())

    def _cancel_turn_voice(self, turn, *, completed=False) -> None:
        entry = self._turns.pop(turn, None)
        if entry is None:
            return
        if not completed and entry.sending:
            entry.sending.cancel()
        if entry.missing_handle is not None:
            entry.missing_handle.cancel()
            entry.missing_handle = None
        if entry.flush_handle is not None:
            entry.flush_handle.cancel()
            entry.flush_handle = None

    def _schedule_turn_flush(self, turn, entry: _TurnVoice, delay: float) -> None:
        if entry.flush_handle is not None:
            entry.flush_handle.cancel()
        entry.flush_handle = self.loop.call_later(delay, self._finish_turn_voice, turn, True)

    @staticmethod
    def _append_turn_pcm(entry: _TurnVoice, pcm: bytearray | bytes, rate: int, channels: int) -> None:
        if not entry.pcm:
            entry.rate, entry.channels = rate, channels
            entry.pcm += pcm
            return
        if rate == entry.rate and channels == entry.channels:
            entry.pcm += pcm
            return
        if entry.channels == 1 and channels == 2:
            prev = np.frombuffer(bytes(entry.pcm), dtype=np.int16)
            entry.pcm = bytearray(np.repeat(prev, 2).tobytes())
            entry.channels = 2
        samples = np.frombuffer(bytes(pcm), dtype=np.int16)
        if channels == 2 and entry.channels == 2:
            samples = samples[:len(samples) // 2 * 2].reshape(-1, 2)
            if rate != entry.rate:
                samples = soxr.resample(samples, rate, entry.rate).astype(np.int16)
        else:
            if channels > 1:
                samples = samples[:len(samples) // channels * channels].reshape(-1, channels).mean(axis=1).astype(np.int16)
            if rate != entry.rate:
                samples = soxr.resample(samples, rate, entry.rate).astype(np.int16)
            if entry.channels > 1:
                samples = np.repeat(samples, entry.channels)
        entry.pcm += samples.tobytes()

    def _finish_turn_voice(self, turn, from_timer: bool = False) -> None:
        entry = self._turns.get(turn)
        if entry is None:
            return
        if from_timer:
            entry.flush_handle = None
            if self._recording(turn):
                return
        if entry.item is None:
            if from_timer:
                self._cancel_turn_voice(turn)
            else:
                entry.audio_done = True
                self._schedule_turn_flush(turn, entry, MISSING_VOICE_SECONDS)
            return
        if not from_timer and self._recording(turn):
            entry.audio_done = True
            return
        if not entry.pcm:
            if from_timer:
                self._voice_failed(entry.item, entry.phones)
                self._cancel_turn_voice(turn)
            return
        self._cancel_turn_voice(turn, completed=True)
        if self.call is not None:
            return
        pcm_bytes = bytes(entry.pcm)
        rate, channels = entry.rate, entry.channels
        item = entry.item
        phones = list(entry.phones)
        relay_phone, stream_id = entry.relay_phone, entry.last_stream_id
        task = asyncio.create_task(
            self._encode_and_keep_turn_voice(item, pcm_bytes, rate, channels, phones, relay_phone, stream_id,
                                            entry.sending)
        )
        self._track_voice(turn, task)

    async def _encode_and_keep_turn_voice(
        self, item: dict, pcm_bytes: bytes, rate: int, channels: int,
        phones: list[Phone], relay_phone, stream_id, sending=None,
    ) -> None:
        try:
            if sending:
                await sending
            opus, ms = await asyncio.to_thread(
                encode_her, np.frombuffer(pcm_bytes, dtype=np.int16), rate, channels
            )
        except Exception as exc:
            self._voice_failed(item, phones)
            logger.warning(_MSG["voice_encode_failed"], exc)
            return
        if self.call is not None or not self._matches_role(item):
            return
        item["opus"], item["ms"] = opus, ms
        item["rev"] = int(item.get("rev", 1)) + 1
        await self._keep_voice(item, phones, relay_phone, stream_id)

    def _missing_voice(self, turn, emotion):
        entry = self._turns.get(turn)
        if entry is None or entry.item is None:
            return
        entry.missing_handle = None
        if entry.received_audio or self._recording(turn):
            return
        self._cancel_turn_voice(turn)
        self._spawn_voice(entry.item, entry.phones, emotion, turn)

    def _cancel_reply(self, turn):
        if turn is not None:
            self._drop_pending_voice(turn)
        self._tell_all({"type": "cancel", "turn": turn})

    def _written(self, body: dict) -> None:
        if body.get("text"):
            item = {"type": "her", "id": item_id(), "t": now_ms(), "text": str(body["text"])}
            if body.get("url"):
                item["link"] = str(body["url"])
            self._keep(item, list(self.phones.values()))

    def _share(self, body: dict) -> None:
        phones = [p for p in self.phones.values() if self.away or p.app == "open" and p.connected or
                  self.call is not None and self.call.phone is p]
        if phones and body.get("url"):
            self._keep({"type": "her", "id": item_id(), "t": now_ms(), "text": _MSG["share_title_fmt"].format(title=body.get("title", "")),
                        "link": str(body["url"])}, phones)

    def _relay_cue(self, sid, turn, dev):
        track = self.relay.streams.get(sid) if self.relay else None
        if track and dev in self.phones and (cue := self._cues.pop(turn, None)):
            self.phones[dev].send({**cue, "relay_stream": sid, "sample": track.total})

    def _audio_start(self, body: dict) -> None:
        sid, rate, channels = body["stream_id"], int(body.get("sample_rate", 32000)), int(body.get("channels", 1))
        turn = body.get("turn_id")
        if self._cancelled(turn) or (body.get("turn_stream") and self.call is None):
            self._finished(sid, False, turn_id=turn)
            return
        relay = body.get("kind") in ("relay", "relay-bed")
        relay_phone = None
        if relay:
            path = self.relay.audio_start(body) if self.relay is not None else None
            if body["kind"] == "relay-bed":
                return
            if path is not None:
                relay_phone = path.wire.device.dev
        if body.get("kind") == "sleep":
            phone = next((p for p in self.phones.values() if p.device.dev.hex() == body.get("session")
                          and p.wireless and p.sleep), None)
            if (phone is not None and (self.bed is None or self.bed.phone is phone)
                    and (self.call is None or self.call.phone is phone)):
                bed = self._bed_for(phone)
                bed.stream = sid
                bed.voice.start_bed(sid, rate, channels, float(body["share"]))
            elif self.client is not None:
                self.loop.run_in_executor(None, self.client.request, "mobile.sleep",
                                          {"session": body["session"], "on": False})
            return
        output = self.call or self.bed
        voice = output.voice if output is not None and not relay else None
        if voice is not None and body.get("session") and body["session"] != output.phone.device.dev.hex():
            self._finished(sid, False, turn_id=turn)
            return
        stream = self._streams[sid] = {"turn": body.get("turn_id")}
        if relay_phone is not None:
            self._relay_cue(sid, stream["turn"], relay_phone)
        if voice is not None:
            voice.start(sid, rate, channels)
            if cue := self._cues.pop(stream["turn"], None):
                phone, session = output.phone, output.phone.session
                if session is not None:
                    voice.on_first_frame(sid, lambda: phone.send({**cue, "seq": session.next_audio_seq}))
            stream["live"] = voice
            if self.call is not None and turn is not None:
                if timeout := self._call_turns.get(turn):
                    timeout.cancel()
                self._call_turns[turn] = None
                if turn not in self.call.speaking:
                    self.call.speaking.add(turn)
                    self.call.phone.send({"type": "speech", "turn": turn, "on": True})
        if self.call is None or relay:
            stream.update(rate=rate, channels=channels, pcm=bytearray(), relay=relay,
                          relay_phone=relay_phone)
            if (turn := stream["turn"]) is not None and (entry := self._turns.get(turn)) is not None:
                if entry.flush_handle is not None:
                    entry.flush_handle.cancel()
                    entry.flush_handle = None

    def _audio_chunk(self, stream_id: int, data: bytes) -> None:
        if self.relay is not None and stream_id in self.relay.streams:
            self.relay.audio_chunk(stream_id, data)
        elif self.bed is not None and self.bed.stream == stream_id:
            self.bed.voice.chunk(stream_id, data)
        if (stream := self._streams.get(stream_id)) is not None:
            if "live" in stream:
                stream["live"].chunk(stream_id, data)
            if "pcm" in stream:
                stream["pcm"] += data

    def _audio_end(self, stream_id: int, whole: bool) -> None:
        if self.relay is not None and stream_id in self.relay.streams:
            self.relay.audio_end(stream_id, whole)
        if self.bed is not None and self.bed.stream == stream_id:
            bed = self.bed
            remaining = bed.voice.end_bed(stream_id)
            bed.stream = None
            bed.tail_until = self.loop.time() + remaining + TAIL
            self._bed_idle(bed)
            return
        stream = self._streams.pop(stream_id, None)
        if stream is None:
            return
        turn_id = stream.get("turn")
        if (voice := stream.get("live")) is not None:
            if whole and turn_id is not None:
                self._stream_turns[stream_id] = turn_id
            (voice.end if whole else voice.cancel)(stream_id)
            if not whole:
                self._stream_turns.pop(stream_id, None)
                self._call_speech_done(turn_id, ended=True)
                self._finished(stream_id, False, turn_id=turn_id)
                if self.bed is not None:
                    self._bed_idle(self.bed)
        elif not stream.get("relay"):
            self._finished(stream_id, whole, turn_id=turn_id)
        if "pcm" not in stream or not whole or not stream["pcm"] or self.call is not None:
            return
        entry = self._turns.get(turn_id)
        if entry is None:
            if turn_id is None:
                return
            entry = self._turns[turn_id] = _TurnVoice(item=None, phones=[])
        self._append_turn_pcm(entry, stream["pcm"], stream["rate"], stream["channels"])
        entry.received_audio = True
        entry.last_stream_id = stream_id
        if stream["relay_phone"] is not None:
            entry.relay_phone = stream["relay_phone"]
        if entry.missing_handle is not None:
            entry.missing_handle.cancel()
            entry.missing_handle = None
        if entry.audio_done and entry.item is not None and not self._recording(turn_id):
            self._finish_turn_voice(turn_id)
        elif not self._recording(turn_id):
            delay = TURN_VOICE_TAIL_SECONDS if entry.item is not None else MISSING_VOICE_SECONDS
            self._schedule_turn_flush(turn_id, entry, delay)

    def _call_speech_done(self, turn, ended=False) -> None:
        call = self.call
        if ended and (timeout := self._call_turns.pop(turn, None)) is not None:
            timeout.cancel()
        if call is None or turn not in call.speaking:
            return
        # A single turn may have multiple PCM streams and follow beats; wait only for this turn to drain.
        for sid in call.voice.pending:
            if self._stream_turns.get(sid, self._streams.get(sid, {}).get("turn")) == turn:
                return
        if turn in self._call_turns:
            # Still wait for reply.audio_done after the first beat drains; timeout covers dropped end events.
            if self._call_turns[turn] is None:
                self._call_turns[turn] = self.loop.call_later(TURN_SECONDS, self._call_speech_done, turn, True)
            return
        call.speaking.remove(turn)
        call.phone.send({"type": "speech", "turn": turn, "on": False})

    def _speech_done(self, turn) -> None:
        self._cues.pop(turn, None)
        self._call_speech_done(turn, ended=True)
        if turn is not None:
            entry = self._turns.get(turn)
            if entry and entry.item and not entry.received_audio and not self._recording(turn):
                # Desktop ended without subscribing PCM; pull from same-turn cache instead of waiting for timeout.
                self._missing_voice(turn, entry.emotion)
            else:
                self._finish_turn_voice(turn)

    def _played(self, stream_id: int) -> None:
        turn_id = self._stream_turns.pop(stream_id, None)
        self._call_speech_done(turn_id)
        self._finished(stream_id, True, turn_id=turn_id)
        if self.bed is not None:
            self._bed_idle(self.bed)

    def _finished(self, stream_id: int, played: bool, *, turn_id=None) -> None:
        if self.client is not None:
            opts = {"turn_id": turn_id} if turn_id is not None else {}
            self.loop.run_in_executor(None, lambda: self.client.playback_finished(stream_id, played, **opts))

    async def _relay_request(self, method, body):
        if self.client is None:
            raise OSError(_MSG["wife_must_be_awake"])
        return await asyncio.to_thread(self.client.request, method, body, timeout=2)

    def _relay_result(self, stream_id, whole, sample, *, final=True):
        if self.client is not None:
            asyncio.create_task(self._report_relay_result(stream_id, whole, sample, final))

    async def _report_relay_result(self, sid, whole, sample, final):
        try:
            await self._relay_request("audio-result", {"id": sid, "played": whole, "samples": sample, "final": final})
        except (OSError, TimeoutError, WifeError) as exc:
            logger.debug(_MSG["playback_progress_failed"], exc)
