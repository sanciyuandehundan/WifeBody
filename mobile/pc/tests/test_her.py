"""Her side with a fake Wife and fake sessions: what he sends goes to her once, her words reach the right phone and
wait there until it has them, her voice comes along when it should."""
import asyncio
import io
import json
import wave
from pathlib import Path
from types import SimpleNamespace as NS

import av
import numpy as np
import pytest
from wife_addon import Client, WifeError
from wife_addon.protocol import split_binary

from mobile.her import ADDON_ID, OUT, REACHABLE, Call, Her
from mobile.store import Device
from mobile.voice import FRAME, VoiceOut, encode_her

_FIX = json.loads((Path(__file__).with_name("fixtures") / "test_her.json").read_text(encoding="utf-8"))


def clip(seconds: float = 0.5, rate: int = 32000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((3000 * np.sin(np.arange(int(rate * seconds)) / 4)).astype(np.int16).tobytes())
    return buffer.getvalue()


class Wife:
    def __init__(self) -> None:
        self.asked, self.uploads, self.subscribed, self.finished, self.master = [], [], [], [], True
        self.sleeping = False
        self.heard = _FIX["im_home"]

    def request(self, method, body=None, *, upload=None, timeout=None):
        self.asked.append((method, body))
        if upload is not None:
            self.uploads.append((method, upload))
        if method in ("input", "mobile.photo"):
            return {"accepted": True, "reply": _FIX["welcome_back"], "emotion": "happy", "sleep_active": self.sleeping}
        if method == "stt":
            return {"text": self.heard, "master": self.master}
        if method == "mobile.sleep":
            before = self.sleeping
            assert "text" not in body and isinstance(body["on"], bool)
            self.sleeping = body["on"]
            return {"active": self.sleeping, "was_active": before, "enabled": True}
        if method in ("mobile.camera", "mobile.biometrics", "mobile.health", "mobile.life_state"):
            return {"ok": True}
        if method == "tts":
            return NS(data=clip())
        if method == "see":
            return {"text": _FIX["ramen"]}
        raise AssertionError(method)

    def subscribe(self, **options):
        self.subscribed.append(options)

    def playback_finished(self, stream_id, played, **opts):
        self.finished.append((stream_id, played, opts))


def session():
    sent = []
    return NS(closed=False, sent=sent, got={"pkg": 1}, message=sent.append, ping_every=5, audio=lambda frame: None)


@pytest.fixture
async def her(tmp_path):
    her = Her(tmp_path / "chat")
    her.client, her.awake = Wife(), True
    her.character = "char_default"
    yield her


def kinds(sent):
    return [m["type"] for m in sent]


async def settle():
    for _ in range(20):
        await asyncio.sleep(0.01)


async def test_health_tracks_role_changes_and_optional_avatar_endpoint(her):
    link = session()
    phone = Device(b"device06", "phone", bytes(32), 0)
    her.connected(link, phone)
    calls = []

    def no_avatar(method, body, **kwargs):
        calls.append(method)
        raise WifeError("not found", status=404)

    her.client.request = no_avatar
    her._sync_health({"name": _FIX["old_role"]}, her._state())
    assert calls == []
    her._sync_health({"name": _FIX["new_role"], "avatar_id": "image"}, her._state())
    await her._avatar_task
    her._sync_health({"name": _FIX["new_role"], "avatar_id": "image"}, her._state())
    assert calls == ["avatar"]
    assert link.sent[-1]["name"] == _FIX["new_role"] and link.sent[-1]["awake"]
    assert link.sent[-1]["character"] == ""
    assert "avatar" not in kinds(link.sent)


async def test_reconnect_pull_and_message_refresh_the_role_before_input(her):
    health = {"awake": False, "character": "a", "name": _FIX["role_a"]}
    her.client.health = health.copy
    her.client.close = lambda: None
    her._voiceprint = lambda action: 0
    her.start()
    try:
        link = session()
        dev = Device(b"refresh1", "phone", bytes(32), 0)
        her.connected(link, dev)
        link.on_message({"type": "hello"})
        await her._poll
        assert link.sent[-1]["awake"] is False
        health.update(awake=True, character="b", name=_FIX["role_b"])
        link.on_message({"type": "state"})
        await her._poll
        assert link.sent[-1]["awake"] and link.sent[-1]["name"] == _FIX["role_b"]
        health.update(character="c", name=_FIX["role_c"])
        link.on_message({"type": "say", "id": "a", "character": "b", "text": _FIX["old_msg"]})
        link.on_message({"type": "say", "id": "b", "character": "c", "text": _FIX["new_msg"]})
        await settle()
        assert [b["text"] for m, b in her.client.asked if m == "input"] == [_FIX["new_msg"]]
        assert link.sent[-1]["character"] == "c"
        health.update(name=_FIX["role_d"])
        again = session()
        her.connected(again, dev)
        await her._poll
        assert again.sent[0]["name"] == _FIX["role_d"]
    finally:
        her.stop()


async def test_avatar_cache_follows_host_only_without_local_override(her):
    import av
    import base64
    from mobile.crypto import unb64

    encoder = av.CodecContext.create("mjpeg", "w")
    encoder.width = encoder.height = 160
    encoder.pix_fmt = "yuvj420p"
    jpeg = bytes(encoder.encode(av.VideoFrame(160, 160, "yuvj420p"))[0])
    assert jpeg.startswith(b"\xff\xd8")
    health = {"character": "a", "name": _FIX["role_a"], "awake": True, "avatar_id": "host"}
    her.store = NS(settings={"avatars": {"a": {"type": "avatar", "id": "stale-local", "jpeg": "AA=="}}})
    her.client.health = health.copy
    her.client.request = lambda *a, **kw: {"avatar_id": "host", "jpeg": base64.b64encode(jpeg).decode()}
    link = session()
    her.connected(link, Device(b"avatar01", "phone", bytes(32), 0))
    link.on_message({"type": "hello"})
    await her._refresh()
    await her._avatar_task
    host_msg = link.sent[-1]
    assert host_msg["type"] == "avatar" and host_msg["id"] == "host"
    assert unb64(host_msg["jpeg"]) == jpeg
    link.on_message({"type": "hello", "avatar_id": "host"})
    assert link.sent[-1]["type"] == "state"
    link.on_message({"type": "state", "avatar_id": ""})
    assert link.sent[-1]["id"] == "host"
    health.update(avatar_id="", character="a", name=_FIX["role_a"])
    await her._refresh()
    # Stale local settings["avatars"] must never override an empty host avatar_id.
    assert link.sent[-1]["avatar_id"] == "" and her.avatar is None


async def test_slow_avatar_cannot_block_chat_or_replace_a_new_role(her):
    import threading

    health = {"name": _FIX["role_a"], "character": "a", "avatar_id": "old"}
    started, release = asyncio.Event(), threading.Event()
    request = her.client.request

    def host(method, *args, **kwargs):
        if method != "avatar":
            return request(method, *args, **kwargs)
        if health["avatar_id"] == "old":
            her.loop.call_soon_threadsafe(started.set)
            release.wait(3)
            return {"avatar_id": "old", "jpeg": "+/8="}
        return {"avatar_id": "new", "jpeg": "AA=="}

    her.client.request, her.client.health, her.client.close = host, health.copy, lambda: None
    her.start()
    try:
        link = session()
        her.connected(link, Device(b"slowjpeg", "phone", bytes(32), 0))
        link.on_message({"type": "hello"})
        await asyncio.wait_for(started.wait(), 1)
        link.on_message({"type": "say", "character": "a", "id": "1", "text": _FIX["hi"]})
        await settle()
        assert "got" in kinds(link.sent)
        health.update(name=_FIX["role_b"], character="b", avatar_id="new")
        link.on_message({"type": "state"})
        await her._poll
        release.set()
        await her._avatar_task
        assert [m["id"] for m in link.sent if m["type"] == "avatar"] == ["new"]
        assert link.sent[-2]["avatar_id"] == "new"
    finally:
        release.set()
        her.stop()


async def test_hotspot_toggle_only_requests_desktop_change(her):
    requests = []
    her.set_pan = requests.append
    link = session()
    her.connected(link, Device(b"protect1", "phone", bytes(32), 0))
    link.on_message({"type": "bt-pan", "on": True})
    her.bt_pan_protected = False
    link.on_message({"type": "bt-pan", "on": True})
    assert requests == [True] and her._state()["bt_pan_protected"] is False


async def test_role_switch_only_sends_state_and_keeps_waiting_messages(her):
    phone, link = Device(b"device07", "phone", bytes(32), 0), session()
    her.paired(phone)
    her._sync_health({"name": _FIX["char_a"], "character": "first"}, her._state())
    her._written({"text": _FIX["undelivered"]})

    her.connected(link, phone)
    her._sync_health({"name": _FIX["char_a"], "character": "second"}, her._state())
    link.on_message({"type": "hello", "app": "open"})
    assert [(m["type"], m["character"]) for m in link.sent[:-1]] == [
        ("state", "first"), ("state", "second"), ("state", "second")]
    waiting = link.sent[-1]
    assert waiting["her"] == _FIX["char_a"] and waiting["character"] == "first"


def test_sdk_call_uplink_and_playback(monkeypatch):
    packets = []
    client = Client(ADDON_ID)
    try:
        monkeypatch.setattr(client, "_ensure", lambda: NS(send=packets.append))
        client.send_uplink_audio(123, b"pcm")
        client.send_uplink_audio(123, b"")
        assert [split_binary(p) for p in packets] == [(123, b"pcm"), (123, b"")]
        monkeypatch.setattr(client, "request", lambda method, body, **_: (method, body))
        assert client.playback_finished(123, True, turn_id=5) == (
            "audio-result", {"id": 123, "played": True, "turn_id": 5})
    finally:
        client.close()


async def test_start_only_polls_health(her):
    her.client.health = lambda: {"name": _FIX["her"]}
    her.client.close = lambda: None
    her.start()
    try:
        await settle()
        assert her.name == _FIX["her"] and her.client.asked == []
    finally:
        her.stop()


async def test_call_caption_follows_playback_queue(her):
    link = session()
    her.connected(link, Device(b"calltest", "phone", bytes(32), 0))
    link.on_message({"type": "call", "on": True})
    try:
        assert her.call.voice.channels == 2
        assert her._subscription()["mobile_call"] == b"calltest".hex()
        assert not her._subscription()["desktop_audio"]
        her._reply({"turn_id": 8, "text": _FIX["here_ya"], "source": ADDON_ID, "voiced": True}, True)
        assert link.sent[-2]["voiced"]
        assert link.sent[-1]["type"] == "her" and link.sent[-1]["text"] == _FIX["here_ya"]
        her._audio_start({"stream_id": 7, "turn_id": 8})
        her._audio_end(7, True)
        her._speech_done(8)
        assert link.sent[-1] == {"type": "speech", "turn": 8, "on": True}
        her.call.voice._finished(7)
        her._speech_done(8)
        assert link.sent.count({"type": "speech", "turn": 8, "on": False}) == 1
    finally:
        her._end_call()


async def test_pending_message_cannot_go_to_a_different_character(her):
    phone, link = Device(b"device08", "phone", bytes(32), 0), session()
    her.connected(link, phone)
    item = {"type": "say", "id": "a1", "t": 1, "text": _FIX["for_first"], "her": _FIX["char_a"], "character": "first"}
    her._sync_health({"name": _FIX["char_a"], "character": "second"}, her._state())
    link.on_message(item)
    await asyncio.sleep(0)
    assert her.client.asked == []
    her._sync_health({"name": _FIX["char_a"], "character": "first"}, her._state())
    link.on_message(item)
    await settle()
    assert {"type": "got", "ids": ["a1"], "her": _FIX["char_a"], "character": "first"} in link.sent


async def test_what_he_types_reaches_her_once_and_her_answer_waits_until_his_phone_has_it(her):
    phone, link = Device(b"1" * 8, "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)
    link.on_message({"type": "hello", "app": "open"})
    orig_request = her.client.request
    turns = iter([101, 102])

    def request_with_turn(method, body=None, *, upload=None, timeout=None):
        resp = orig_request(method, body, upload=upload, timeout=timeout)
        if method == "input":
            turn = next(turns)
            resp["turn_id"] = turn
            if body.get("voice"):
                her.loop.call_soon_threadsafe(her._audio_start, {"stream_id": turn, "turn_id": turn, "sample_rate": 32000, "channels": 1})
                her.loop.call_soon_threadsafe(her._audio_chunk, turn, np.full(16000, 100, dtype=np.int16).tobytes())
                her.loop.call_soon_threadsafe(her._audio_end, turn, True)
                her.loop.call_soon_threadsafe(her._speech_done, turn)
        return resp

    her.client.request = request_with_turn
    said = {"type": "say", "id": "a1", "t": 1, "character": her.character, "text": _FIX["im_home"]}
    link.on_message(said)
    await settle()
    answer = next(m for m in link.sent if m["type"] == "her")
    assert answer["text"] == _FIX["welcome_back"] and "opus" not in answer                 # typed: she types back
    link.on_message({"type": "say", "id": "a2", "t": 2, "character": her.character, "text": _FIX["speak_to_me"], "voice": True})
    await settle()
    if her._voice_tasks:
        await asyncio.gather(*her._voice_tasks)
    await asyncio.sleep(0)
    assert [m for m in link.sent if m["type"] == "her"][-1]["ms"] == 500        # unless he asked for her voice
    assert not any(m == "tts" for m, _ in her.client.asked)
    assert {"type": "got", "ids": ["a1"], "character": her.character} in link.sent
    link.on_message(said)                                                       # sent again: only confirmed
    await settle()
    assert [m for m, _ in her.client.asked].count("input") == 2
    her.ended(link, phone)                                                      # gone before it said `got`
    again = session()
    her.connected(again, phone)
    again.on_message({"type": "hello", "app": "open"})
    assert answer in again.sent
    again.on_message({"type": "got", "ids": [{"id": m["id"], "rev": m.get("rev", 1)} for m in again.sent if m["type"] == "her"]})
    assert her.phones[phone.dev].outbox.waiting() == []


async def test_his_voice_message_is_answered_with_her_voice_but_not_if_it_is_not_his_voice(her):
    phone, link = Device(b"2" * 8, "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)
    orig_request = her.client.request

    def request_with_pcm(method, body=None, *, upload=None, timeout=None):
        resp = orig_request(method, body, upload=upload, timeout=timeout)
        if method == "input":
            resp["turn_id"] = 201
            her.loop.call_soon_threadsafe(her._audio_start, {"stream_id": 201, "turn_id": 201, "sample_rate": 32000, "channels": 1})
            her.loop.call_soon_threadsafe(her._audio_chunk, 201, np.full(16000, 100, dtype=np.int16).tobytes())
            her.loop.call_soon_threadsafe(her._audio_end, 201, True)
            her.loop.call_soon_threadsafe(her._speech_done, 201)
        return resp

    her.client.request = request_with_pcm
    recording = encode_her(np.zeros(16000, dtype=np.int16), 16000)[0]
    link.on_message({"type": "voice", "id": "v1", "t": 1, "character": her.character, "ms": 1000, "opus": recording})
    await settle()
    if her._voice_tasks:
        await asyncio.gather(*her._voice_tasks)
    await asyncio.sleep(0)
    heard = next(m for m in link.sent if m["type"] == "heard")
    assert heard == {"type": "heard", "id": "v1", "text": _FIX["im_home"], "ok": True, "character": her.character, "her": ""}
    assert ("input", {"text": _FIX["im_home"], "msg_id": "v1", "t": 1, "session": phone.dev.hex(), "character": her.character, "input_type": "voice", "present": False, "voice": True, "wait": True}) \
        in her.client.asked
    answers = [m for m in link.sent if m["type"] == "her"]
    assert answers[0]["text"] == _FIX["welcome_back"] and answers[-1]["id"] == answers[0]["id"] and answers[-1]["ms"] == 500
    assert not any(method == "tts" for method, _ in her.client.asked)
    her.client.master = False                                                   # someone else's voice
    link.on_message({"type": "voice", "id": "v2", "t": 2, "character": her.character, "ms": 1000, "opus": recording})
    await settle()
    assert {"type": "heard", "id": "v2", "text": _FIX["im_home"], "ok": False, "character": her.character, "her": ""} in link.sent
    assert {"type": "got", "ids": ["v2"], "character": her.character} in link.sent and [m for m, _ in her.client.asked].count("input") == 1


async def test_a_photo_is_described_to_her(her):
    phone, link = Device(b"3" * 8, "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)
    link.on_message({"type": "photo", "id": "p1", "t": 1, "character": her.character, "jpeg": "AAAA", "text": _FIX["my_dinner"]})
    await settle()
    # Direct raw photo upload via mobile.photo avoids secondary see -> input round-trips and keeps pixels intact.
    method, body = her.client.asked[-1]
    assert method == "mobile.photo"
    assert body["text"] == _FIX["photo_dinner"]
    assert body["msg_id"] == "p1"
    assert body["character"] == her.character
    assert body["input_type"] == "photo"
    assert ("mobile.photo", b"\x00\x00\x00") in her.client.uploads
    assert not any(m == "see" for m, _ in her.client.asked)


async def test_while_he_is_away_what_she_says_goes_to_every_phone_with_her_voice(her):
    here, there = Device(b"4" * 8, _FIX["xiaomi"], b"k" * 32, 0), Device(b"5" * 8, "iPhone", b"k" * 32, 0)
    link = session()
    her.connected(link, here)
    her._phone(there)                                                            # paired, not connected now
    her._reply({"turn_id": 7, "text": _FIX["what_doing"], "source": "desktop"}, True)
    assert "her" not in kinds(link.sent)                                         # he is at the computer
    her._presence(True)
    await settle()
    assert her.client.subscribed[-1] == {"topics": her._subscription()["topics"], "audio": True, "audio_owner": True,
                                         "context": REACHABLE, "desktop_audio": False, "mobile_call": ""}
    her._reply({"turn_id": 8, "text": _FIX["where_went"], "source": "auto"}, True)
    her._audio_start({"stream_id": 3, "turn_id": 8, "sample_rate": 32000, "channels": 1})
    her._audio_chunk(3, (np.ones(16000, dtype=np.int16) * 100).tobytes())
    her._audio_end(3, True)
    her._speech_done(8)
    await asyncio.gather(*her._voice_tasks)
    mine = [m for m in link.sent if m["type"] == "her"]
    assert [m["text"] for m in mine] == [_FIX["where_went"], _FIX["where_went"]] and mine[1]["ms"] == 500
    later = her.phones[there.dev].outbox.waiting()
    assert len(later) == 1 and later[0]["opus"] == mine[1]["opus"]               # for the iPhone when it comes
    link.on_message({"type": "hello", "app": "open"})
    await settle()
    assert her.client.subscribed[-1]["context"] == OUT


async def test_her_answer_as_she_writes_it_goes_to_the_phone_that_asked(her):
    phone, link = Device(b"6" * 8, "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)
    her._asking = her.phones[phone.dev]
    her._reply({"turn_id": 9, "text": _FIX["welcome"], "source": ADDON_ID}, False)
    assert link.sent[-1] == {"type": "reply", "turn": 9, "text": _FIX["welcome"], "final": False, "character": her.character}


async def test_silent_text_never_restarts_audio_on_the_phone(her):
    device, link = Device(b"silent01", "phone", b"k" * 32, 0), session()
    her.connected(link, device)
    phone = her.phones[device.dev]
    link.on_message({"type": "hello", "app": "open", "voice_replies": True})
    original = her.client.request

    def silent(method, body, **kwargs):
        result = original(method, body, **kwargs)
        if method == "input":
            result.update(turn_id=7, voice_allowed=False)
        return result

    her.client.request = silent
    await her._answer(phone, {"type": "say", "text": "a", "character": her.character, "voice": True, "id": "1", "t": 1})
    her._reply({"turn_id": 8, "text": "b", "source": "desktop", "voiced": False,
                "voice_allowed": False}, True)
    await asyncio.sleep(0)
    assert [m["text"] for m in link.sent if m["type"] == "her"] == [_FIX["welcome_back"], "b"]
    assert not her._turns and not her._voice_tasks
    assert [m for m, _ in her.client.asked] == ["input"]


async def test_character_change_drops_pending_voice(her):
    device, link = Device(b"silent02", "phone", b"k" * 32, 0), session()
    her.connected(link, device)
    link.on_message({"type": "hello", "app": "open", "voice_replies": True})
    her._reply({"turn_id": 6, "text": "a", "source": "auto", "voiced": True}, True)
    pending = her._turns[6].missing_handle
    her._sync_health({"character": "b", "awake": True}, her._state())
    assert pending.cancelled() and 6 not in her._turns
    her._missing_voice(6, "happy")
    await settle()
    assert not her._voice_tasks
    assert not her.client.asked


async def test_voice_preference_applies_to_spontaneous_replies_without_queueing_on_bluetooth(her):
    device, link = Device(b"voiceone", "phone", b"k" * 32, 0), session()
    her.connected(link, device)
    ble_sent = []
    her.phones[device.dev].bluetooth = NS(closed=False, message=ble_sent.append)
    link.on_message({"type": "hello", "app": "open", "voice_replies": True})
    assert her._subscription()["desktop_audio"] and not her._subscription()["audio_owner"]
    her._reply({"turn_id": 10, "text": _FIX["youre_back"], "source": "auto", "voiced": False}, True)
    await settle()
    text, voice = [m for m in link.sent if m["type"] == "her"]
    assert text["id"] == voice["id"] and "opus" not in text and voice["opus"] and voice["ms"] == 500
    assert [name for name, _ in her.client.asked] == ["tts"]
    assert not ble_sent

    link.on_message({"type": "prefs", "voice_replies": False})
    her._reply({"turn_id": 11, "text": _FIX["im_here"], "source": "auto"}, True)
    assert link.sent[-1]["text"] == _FIX["im_here"] and "opus" not in link.sent[-1]

    link.on_message({"type": "prefs", "voice_replies": True})
    her.call = NS(phone=her.phones[device.dev], near=True)
    her._reply({"turn_id": 12, "text": _FIX["heard_you"], "source": "auto", "voiced": False}, True)
    await settle()
    assert link.sent[-1]["text"] == _FIX["heard_you"] and "opus" not in link.sent[-1]
    assert [name for name, _ in her.client.asked] == ["tts"]


async def test_spontaneous_voice_reuses_relay_audio_and_marks_only_the_listening_phone(her):
    devices = [Device(id, "phone", b"k" * 32, 0) for id in (b"listen01", b"listen02")]
    links = [session(), session()]
    for device, link in zip(devices, links):
        her.connected(link, device)
        link.on_message({"type": "hello", "app": "open", "voice_replies": True})
    path = NS(wire=NS(device=devices[0]))
    her.relay = NS(audio_start=lambda _: path, streams={12: path}, audio_chunk=lambda *_: None,
                   audio_end=lambda sid, _: her.relay.streams.pop(sid))
    her._reply({"turn_id": 10, "text": _FIX["listen_to_me"], "voiced": True}, True)
    her._audio_start({"stream_id": 12, "turn_id": 10, "kind": "relay"})
    her._missing_voice(10, None)
    her._audio_chunk(12, np.full(16000, 100, dtype=np.int16).tobytes())
    her._audio_end(12, True)
    her._missing_voice(10, None)
    her._speech_done(10)
    await asyncio.gather(*her._voice_tasks)
    await asyncio.sleep(0)
    assert not her.client.asked
    first, second = [link.sent[-1] for link in links]
    assert first["opus"] == second["opus"] and first["ms"] == 500
    assert first["relay_stream"] == 12 and "relay_stream" not in second


@pytest.mark.parametrize("kind", ["say", "voice", "sleep"])
async def test_bedtime_goes_to_one_phone_as_stereo_then_drains(her, kind):
    device = Device(b"s" * 8, "iPhone", b"k" * 32, 0)
    other = Device(b"o" * 8, _FIX["other_phone"], b"k" * 32, 0)
    link, elsewhere = session(), session()
    packets = []
    started, answered, played, stopped = (asyncio.Event() for _ in range(4))

    def message(item):
        link.sent.append(item)
        if item["type"] == "sleep":
            (started if item["on"] else stopped).set()
        if item["type"] == "her":
            answered.set()

    def audio(packet):
        packets.append(packet)
        if len(packets) >= 5:
            played.set()

    link.message, link.audio = message, audio
    her.sleep_supported = True
    her.connected(link, device)
    her.connected(elsewhere, other)
    link.on_message({"type": "hello", "app": "open", "sleep": True})
    her.client.heard = _FIX["put_me_to_sleep"]
    her.client.sleeping = kind != "sleep"  # Decided by host; do not parse input in the mobile bridge
    item = {"type": kind, "id": "user", "t": 1, "character": her.character}
    if kind == "say":
        item["text"] = _FIX["put_me_to_sleep"]
    elif kind == "voice":
        item["opus"] = encode_her(np.zeros(16000, dtype=np.int16), 16000)[0]
    else:
        item["on"] = True
    link.on_message(item)
    await asyncio.wait_for(started.wait(), 5)
    assert {"type": "sleep", "on": True} in link.sent
    assert "sleep" not in kinds(elsewhere.sent)
    assert her._subscription()["audio_owner"]
    if kind != "sleep":
        await asyncio.wait_for(answered.wait(), 5)
        requests = [b for m, b in her.client.asked if m == "input"]
        assert len(requests) == 1 and requests[0]["session"] == device.dev.hex()
        assert requests[0]["input_type"] == ("voice" if kind == "voice" else "text")
        assert not any(m == "mobile.sleep" for m, _ in her.client.asked)
        assert not any(method == "tts" for method, _ in her.client.asked)
    her._audio_start({"stream_id": 31, "session": device.dev.hex(), "kind": "sleep",
                      "sample_rate": 48000, "channels": 2, "share": .14})
    bed = np.zeros((960, 2), dtype="<i2")
    bed[:, 0] = 1000 * np.sin(np.arange(960) * np.pi / 40)
    for _ in range(10):
        her._audio_chunk(31, bed.tobytes())
    await asyncio.wait_for(played.wait(), 5)
    decoder = av.CodecContext.create("libopus", "r")
    decoder.sample_rate, decoder.layout = 48000, "stereo"
    pcm = np.concatenate([frame.to_ndarray().T if frame.format.is_planar else frame.to_ndarray().reshape(-1, 2)
                          for packet in packets for frame in decoder.decode(av.Packet(packet))])
    left, right = np.max(np.abs(pcm.astype(float)), axis=0)
    assert left > 0 and left > 5 * right
    link.on_message({"type": "sleep", "on": False})
    her._audio_end(31, True)
    await asyncio.wait_for(stopped.wait(), 5)
    assert link.sent[-1] == {"type": "sleep", "on": False}
    assert her.bed is None


async def test_away_a_message_she_wrote_for_his_phone_goes_to_every_phone_as_written(her):
    # WifeBody message_phone (the user, 2026-11-08: a message reads differently from what she says aloud)
    here, there = Device(b"4" * 8, _FIX["xiaomi"], b"k" * 32, 0), Device(b"5" * 8, "iPhone", b"k" * 32, 0)
    link = session()
    her.connected(link, here)
    her._phone(there)
    her._written({"text": _FIX["share_westlake"], "title": _FIX["share_title"],
                  "url": "https://www.bilibili.com/video/BV1xx411c7mD"})
    [mine] = [m for m in link.sent if m["type"] == "her"]
    assert mine["text"] == _FIX["share_westlake"] and mine["link"].endswith("BV1xx411c7mD")
    assert "opus" not in mine and len(her.phones[there.dev].outbox.waiting()) == 1


async def test_after_a_restart_what_she_writes_waits_for_a_phone_not_yet_connected(tmp_path):
    """audit-1117: her phones were known only once one dialled; restarted while his phone was away, what she wrote
    for it went nowhere."""
    phone = Device(b"6" * 8, _FIX["xiaomi"], b"k" * 32, 0)
    her = Her(tmp_path / "chat", [phone])
    her.client, her.awake = Wife(), True
    her._written({"text": _FIX["home_yet"]})
    assert [m["text"] for m in her.phones[phone.dev].outbox.waiting()] == [_FIX["home_yet"]]


async def test_mobile_sensory_uplinks_forward_camera_and_biometrics(her):
    phone, link = Device(b"sense001", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)

    raw_jpeg = b"\xff\xd8\xff\xe0fake-jpeg-bytes\xff\xd9"
    from mobile.crypto import b64
    link.on_message({
        "type": "camera_frame",
        "ts": 1733580000123,
        "trigger": "speech",
        "facing": "front",
        "jpeg": b64(raw_jpeg),
    })
    link.on_message({
        "type": "biometrics",
        "source": "bluetooth_audio_healthkit",
        "bpm": 78.5,
        "baseline_bpm": 70.0,
        "delta_bpm": 8.5,
        "trend": "rising",
        "quality": "good",
        "ts_ms": 1733580001234,
    })
    # Incomplete biometrics (missing source/trend/quality/ts_ms) and missing camera ts must be rejected fail-closed.
    link.on_message({"type": "biometrics", "bpm": 80.0})
    link.on_message({"type": "camera_frame", "trigger": "speech", "facing": "front", "jpeg": b64(raw_jpeg)})
    await settle()

    assert ("mobile.camera", {
        "session": phone.dev.hex(),
        "character": her.character,
        "ts": 1733580000.123,
        "trigger": "speech",
        "facing": "front",
    }) in her.client.asked
    assert ("mobile.camera", raw_jpeg) in her.client.uploads
    assert ("mobile.biometrics", {
        "session": phone.dev.hex(),
        "character": her.character,
        "source": "bluetooth_audio_healthkit",
        "bpm": 78.5,
        "baseline_bpm": 70.0,
        "delta_bpm": 8.5,
        "trend": "rising",
        "quality": "good",
        "timestamp": 1733580001.234,
    }) in her.client.asked
    assert len(her.client.asked) == 2


async def test_health_ack_requires_the_night_to_have_reached_the_current_role(her):
    device, link = Device(b"health07", "phone", bytes(32), 0), session()
    her.connected(link, device)
    sample = {"sleep":{"night_key":"N1","in_bed_min":450},"workout":{"duration_min":35,"avg_hr":91}}
    answers = iter([{"accepted":True}, {"accepted":False}, {"accepted":True,"sleep_accepted":"N2"},
                    {"accepted":True,"sleep_accepted":"N1"}])
    def reply(method, body, **kwargs):
        assert method == "mobile.health" and "avg_hr" not in body["workout"]
        return next(answers)
    her.client.request = reply
    for _ in range(4):
        await her._health(her.phones[device.dev],sample)
    assert [v for v in link.sent if v["type"]=="health_ack"] == [
        {"type":"health_ack", "night_key":"N1", "ok":True}]


async def test_voiceprint_match_is_not_an_empty_transcript_success(her):
    from tests.test_mobile_closure import _encode_phone_opus
    device, link = Device(b"asrempty", "phone", bytes(32), 0), session()
    her.client.heard = ""
    her.connected(link, device)
    await her._answer(her.phones[device.dev], {"id": "v1", "type": "voice", "character": her.character, "opus": _encode_phone_opus()})
    receipt = next(m for m in link.sent if m["type"]=="heard")
    assert receipt["reason"] == "empty" and not receipt["ok"]
    assert [m for m, _ in her.client.asked] == ["stt"]


async def test_mobile_health_and_life_state_forward_non_empty_sections(her):
    phone, link = Device(b"life0001", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)

    link.on_message({
        "type": "health",
        "ts": 1733600000.5,
        "sleep": {"night_key": "2026-12-08", "in_bed_min": 420},
        "activity": {"steps": 5200, "distance_m": 3800},
        "workout": {},
    })
    link.on_message({"type": "health", "ts": 1733600001.0})
    link.on_message({
        "type": "life_state",
        "ts": 1733600002.25,
        "motion": {"activity": "walking", "confidence": "high", "since_ts": 1733599950.0},
        "head": {"gesture": "nod", "turn_dir": "left", "yaw_deg": -24},
        "device": {"battery_pct": 14, "low_battery": True, "charging": False, "locked": False},
    })
    link.on_message({"type": "life_state", "ts": 1733600003.0, "device": {}})
    await settle()

    assert her.client.asked == [
        ("mobile.health", {
            "session": phone.dev.hex(),
            "character": her.character,
            "ts": 1733600000.5,
            "sleep": {"night_key": "2026-12-08", "in_bed_min": 420},
            "activity": {"steps": 5200, "distance_m": 3800},
        }),
        ("mobile.life_state", {
            "session": phone.dev.hex(),
            "character": her.character,
            "ts": 1733600002.25,
            "motion": {"activity": "walking", "confidence": "high", "since_ts": 1733599950.0},
            "head": {"gesture": "nod", "turn_dir": "left", "yaw_deg": -24},
            "device": {"battery_pct": 14, "low_battery": True, "charging": False, "locked": False},
        }),
    ]


async def test_sync_health_forwards_sensory_gates_to_phone_state(her):
    phone, link = Device(b"gates001", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)
    assert link.sent[-1]["gates"] == Her._DEFAULT_DENY_GATES

    gates = {
        "camera": False,
        "heart_rate": True,
        "health_sleep": True,
        "motion_activity": False,
        "device_state": True,
        "location": True,
    }
    her._sync_health({"name": _FIX["her"], "sensory_gates": gates}, her._state())
    assert link.sent[-1]["type"] == "state"
    assert link.sent[-1]["gates"] == gates

    count = len(link.sent)
    her._sync_health({"name": _FIX["her"], "sensory_gates": gates}, her._state())
    assert len(link.sent) == count

    updated = {**gates, "health_sleep": False, "motion_activity": True}
    her._sync_health({"name": _FIX["her"], "sensory_gates": updated}, her._state())
    assert link.sent[-1]["gates"] == updated
    her._sync_health({"name": _FIX["her"]}, her._state())
    assert link.sent[-1]["gates"] == Her._DEFAULT_DENY_GATES
    her._sync_health({"name": _FIX["her"], "awake": False, "sensory_gates": gates}, her._state())
    assert not link.sent[-1]["awake"] and link.sent[-1]["gates"] == Her._DEFAULT_DENY_GATES


async def test_computer_location_toggle_reaches_connected_phone_without_reconnect_or_polling(her):
    phone, link = Device(b"loc00001", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)
    gates = {key: False for key in Her._DEFAULT_DENY_GATES}
    her._sync_health({"name": _FIX["her"], "sensory_gates": gates}, her._state())
    assert link.sent[-1]["gates"]["location"] is False

    # Enabling location on PC pushes sensory_gates immediately without waiting for the 10s poll.
    assert "sensory_gates" in her._subscription()["topics"]
    her._gates_changed({**gates, "location": True})
    assert link.sent[-1]["type"] == "state"
    assert link.sent[-1]["gates"]["location"] is True and link.sent[-1]["gates"]["camera"] is False

    # Duplicate events are ignored; disabling also pushes immediately; invalid payloads are dropped.
    count = len(link.sent)
    her._gates_changed({**gates, "location": True})
    assert len(link.sent) == count
    her._gates_changed({**gates, "location": False})
    assert link.sent[-1]["gates"]["location"] is False
    count = len(link.sent)
    her._gates_changed("bad")
    assert len(link.sent) == count


async def test_mobile_life_state_forwards_moving_away_and_micro_presence(her):
    phone, link = Device(b"life0002", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)

    link.on_message({
        "type": "life_state",
        "ts": 1733601000.0,
        "motion": {"moving_away": True, "distance_m": 2.4},
        "device": {"earbud_connected": True, "late_night_wake": True},
    })
    await settle()

    assert her.client.asked == [
        ("mobile.life_state", {
            "session": phone.dev.hex(),
            "character": her.character,
            "ts": 1733601000.0,
            "motion": {"moving_away": True, "distance_m": 2.4},
            "device": {"earbud_connected": True, "late_night_wake": True},
        }),
    ]


async def test_pending_udp_cannot_steal_ble_ack(her):
    device, wifi = Device(b"ble00003", "iPhone", bytes(32), 0), session()
    wifi.got["pkg"] = 0
    sent = []
    wire = NS(device=device, closed=False, message=sent.append)
    her._bluetooth(wire, True)
    her.connected(wifi, device)
    phone = her.phones[device.dev]
    phone.send({"type": "got"})
    assert sent[-1] == {"type": "got"} and not wifi.sent
    wifi.got["pkg"] = 1
    phone.send({"type": "state"})
    assert wifi.sent == [{"type": "state"}]
    phone.ble_waiting = "old"
    her._bluetooth(wire, False)
    assert phone.ble_waiting is None and phone.bluetooth is None


async def test_ble_returned_room_threshold_cooldown_and_usb_exclusion(her, monkeypatch):
    device = Device(b"ble00001", "iPhone", b"k" * 32, 0)
    now = [10000.0]
    monkeypatch.setattr(her, "_now", lambda: now[0])

    def fake_ble():
        sent = []
        return NS(device=device, closed=False, session=True, sent=sent, message=sent.append)

    def fake_usb():
        sent = []
        return NS(device=device, closed=False, session=True, sent=sent, message=sent.append)

    # 1. Initial connect -> disconnect -> reconnect after 899s (< 15m): must NOT trigger
    wire1 = fake_ble()
    her._bluetooth(wire1, True)
    her._message(her.phones[device.dev], {"type": "hello", "device_state": True}, bluetooth=True)
    her.gates = {"device_state": True}
    now[0] += 10.0
    her._bluetooth(wire1, False)
    now[0] += 899.0
    wire2 = fake_ble()
    her._bluetooth(wire2, True)
    await settle()
    assert her.client.asked == []

    # 2. Disconnect -> reconnect after 1200s (20m >= 15m): MUST trigger away_minutes=20
    her._bluetooth(wire2, False)
    now[0] += 1200.0
    wire3 = fake_ble()
    her._bluetooth(wire3, True)
    await settle()
    assert her.client.asked == [
        ("mobile.life_state", {
            "session": device.dev.hex(),
            "ts": now[0],
            "ble_returned_room": {"away_minutes": 20},
        }),
    ]

    # 3. USB stays connected during a 1800s BLE gap: must NOT false-trigger
    her.client.asked.clear()
    usb = fake_usb()
    her._usb(usb, True)
    her._bluetooth(wire3, False)
    now[0] += 1800.0
    wire4 = fake_ble()
    her._bluetooth(wire4, True)
    await settle()
    assert her.client.asked == []

    # 4. USB unplugged, BLE disconnects >= 15m, reconnects after cooldown -> triggers again
    her._usb(usb, False)
    her._bluetooth(wire4, False)
    now[0] += 960.0
    wire5 = fake_ble()
    her._bluetooth(wire5, True)
    await settle()
    assert her.client.asked == [
        ("mobile.life_state", {
            "session": device.dev.hex(),
            "ts": now[0],
            "ble_returned_room": {"away_minutes": 16},
        }),
    ]


async def test_ble_return_requires_device_state_on_both_sides(her):
    device = Device(b"ble00002", "iPhone", b"k" * 32, 0)
    phone = her._phone(device)
    for local, remote in [(True, False), (False, True)]:
        phone.device_state = local
        her.gates = {"device_state": remote}
        phone.ble_disconnected_at = her._now() - 1200
        her._bluetooth(NS(device=device, closed=False, message=lambda _: True), True)
        assert phone.ble_return_reported_at == 0


async def test_life_state_forwards_micro_motions_device_cues_stairs_and_tolerates_malformed(her):
    phone, link = Device(b"life0003", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)

    # Full valid micro-motion, device cues, and barometer stairs
    link.on_message({
        "type": "life_state",
        "ts": 1733602000.0,
        "head": {"micro_motion": "rhythmic_bob"},
        "device": {
            "dark_room_screen": True,
            "single_earbud_off": True,
            "phone_above_face": True,
            "charger_event": "plugged_bedtime",
        },
        "motion": {"stairs_climbed_floors": 4},
    })
    # Mixed valid + malformed fields: invalid fields stripped, valid ones still forwarded
    link.on_message({
        "type": "life_state",
        "ts": "not-a-timestamp",
        "head": {"micro_motion": "rhythmic_bob"},
        "device": {
            "dark_room_screen": "yes",
            "single_earbud_off": 1,
            "phone_above_face": True,
            "charger_event": "",
        },
        "motion": {"stairs_climbed_floors": "bad"},
    })
    # Entirely malformed payload: safely ignored without error
    link.on_message({
        "type": "life_state",
        "head": {"micro_motion": 123},
        "device": {"dark_room_screen": "nope", "charger_event": None},
        "motion": {"stairs_climbed_floors": True},
    })
    await settle()

    assert her.client.asked == [
        ("mobile.life_state", {
            "session": phone.dev.hex(),
            "character": her.character,
            "ts": 1733602000.0,
            "head": {"micro_motion": "rhythmic_bob"},
            "device": {
                "dark_room_screen": True,
                "single_earbud_off": True,
                "phone_above_face": True,
                "charger_event": "plugged_bedtime",
            },
            "motion": {"stairs_climbed_floors": 4},
        }),
        ("mobile.life_state", {
            "session": phone.dev.hex(),
            "character": her.character,
            "head": {"micro_motion": "rhythmic_bob"},
            "device": {"phone_above_face": True},
        }),
    ]


async def test_state_always_sends_default_deny_gates_when_asleep_or_gates_none(her):
    # 1. awake=True but gates=None -> fail-closed default deny gates
    her.awake = True
    her.gates = None
    state = her._state()
    assert state["gates"] == Her._DEFAULT_DENY_GATES
    assert state["gates"] is not Her._DEFAULT_DENY_GATES

    # 2. awake=False with gates previously populated -> still fail-closed default deny gates
    her.gates = {k: True for k in Her._DEFAULT_DENY_GATES}
    her.awake = False
    asleep_state = her._state()
    assert asleep_state["awake"] is False
    assert asleep_state["gates"] == Her._DEFAULT_DENY_GATES

    # 3. awake=False and gates=None (disconnect path) -> still includes default deny gates
    her.gates = None
    dropped_state = her._state()
    assert dropped_state["gates"] == Her._DEFAULT_DENY_GATES


async def test_cancel_only_removes_that_turn_even_while_pcm_and_encoding_are_pending(her):
    cancelled, sent = [], []
    voice = NS(pending={71, 72}, cancel=lambda sid: (cancelled.append(sid), voice.pending.remove(sid)))
    her.call = NS(voice=voice, phone=NS(send=sent.append), speaking={8})
    her._streams[71] = {"turn": 7, "live": voice}
    her._stream_turns[72] = 8
    for turn in (7, 8):
        her._track_voice(turn, asyncio.create_task(asyncio.Event().wait()))

    her._cancel_reply(7)
    her._audio_end(71, True)
    await settle()
    assert cancelled == [71] and 72 in voice.pending
    assert list(her._voice_tasks.values()) == [8]
    assert her.client.finished == [(71, False, {"turn_id": 7})]

    her._cancel_reply(8)
    await settle()
    assert cancelled == [71, 72] and not her._stream_turns and not her._voice_tasks
    assert her.client.finished[-1] == (72, False, {"turn_id": 8})
    assert sent == [{"type": "speech", "turn": 8, "on": False}]


async def test_audio_end_cancel_does_not_leak_stream_turns(her):
    cancelled = []
    ended = []
    fake_voice = NS(end=ended.append, cancel=cancelled.append)

    her._streams[101] = {"turn": 501, "live": fake_voice}
    her._audio_end(101, False)
    await settle()

    assert cancelled == [101]
    assert ended == []
    assert 101 not in her._stream_turns
    assert (101, False, {"turn_id": 501}) in her.client.finished

    # Contrast: whole=True records stream_turns until _played pops it
    her._streams[102] = {"turn": 502, "live": fake_voice}
    her._audio_end(102, True)
    assert ended == [102]
    assert her._stream_turns.get(102) == 502
    her._played(102)
    await settle()
    assert 102 not in her._stream_turns
    assert (102, True, {"turn_id": 502}) in her.client.finished


def test_session_pong_updates_rtt_and_ignores_invalid_timestamps(monkeypatch):
    from mobile.session import PONG, Session

    fixed_ms = 1_700_000_000_000
    monkeypatch.setattr("mobile.session.time.time", lambda: fixed_ms / 1000.0)
    k1, k2 = b"\x11" * 32, b"\x22" * 32
    seen = []
    client = Session(lambda data, addr: server.received(data, ("127.0.0.1", 1)), b"sid1", k1, k2, ("127.0.0.1", 2))
    server = Session(lambda data, addr: client.received(data, ("127.0.0.1", 2)), b"sid1", k2, k1, ("127.0.0.1", 1))
    client.on_rtt = seen.append

    # Real PING -> PONG round-trip
    client.ping()
    assert client.rtt_ms == 0 and seen == [0]

    # Valid 42ms PONG updates rtt_ms and invokes on_rtt
    server._packet(PONG, (fixed_ms - 42).to_bytes(8, "big"))
    assert client.rtt_ms == 42 and seen == [0, 42]

    # Future timestamps, timestamps older than 60s, and short packets are ignored
    server._packet(PONG, (fixed_ms + 500).to_bytes(8, "big"))
    server._packet(PONG, (fixed_ms - 60001).to_bytes(8, "big"))
    server._packet(PONG, b"\x01\x02")
    assert client.rtt_ms == 42 and seen == [0, 42]


async def test_regular_message_skips_mobile_sleep_rpc(her):
    phone, link = Device(b"nosleep1", "iPhone", b"k" * 32, 0), session()
    her.sleep_supported = True
    her.connected(link, phone)
    link.on_message({"type": "hello", "app": "open", "sleep": True})
    link.on_message({"type": "say", "id": "r1", "t": 1, "character": her.character, "text": _FIX["what_to_eat"]})
    await settle()
    assert not any(method == "mobile.sleep" for method, _ in her.client.asked)
    assert any(method == "input" and body["text"] == _FIX["what_to_eat"] for method, body in her.client.asked)

    link.on_message({"type": "say", "id": "r2", "t": 2, "character": her.character, "text": _FIX["put_me_to_sleep"]})
    await settle()
    try:
        assert not any(m == "mobile.sleep" for m, _ in her.client.asked)
        assert [(b["msg_id"], b["input_type"]) for m, b in her.client.asked if m == "input"] == [("r1", "text"), ("r2", "text")]
        assert her.bed is None
    finally:
        her._drop_bed(stop_source=False)


async def test_voice_synthesis_runs_in_background_without_blocking_next_message(her):
    import threading

    phone, link = Device(b"fasttts1", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)
    tts_started = asyncio.Event()
    tts_release = threading.Event()
    second_got = asyncio.Event()
    original_request = her.client.request

    def slow_tts(method, body=None, **kwargs):
        if method == "tts":
            her.loop.call_soon_threadsafe(tts_started.set)
            tts_release.wait(5)
        resp = original_request(method, body, **kwargs)
        if method == "input":
            resp["turn_id"] = 401 if body["msg_id"] == "q1" else 402
        return resp

    def capture(msg):
        link.sent.append(msg)
        if msg.get("type") == "got" and "q2" in (msg.get("ids") or []):
            second_got.set()

    her.client.request = slow_tts
    link.message = capture

    link.on_message({"type": "say", "id": "q1", "t": 1, "character": her.character, "text": _FIX["clause_1"], "voice": True})
    link.on_message({"type": "say", "id": "q2", "t": 2, "character": her.character, "text": _FIX["clause_2"]})
    await settle()
    her._speech_done(401)
    try:
        await asyncio.wait_for(tts_started.wait(), 3)
        await asyncio.wait_for(second_got.wait(), 3)
        # Second message receives reply and ack before the first TTS finishes
        assert [b["text"] for m, b in her.client.asked if m == "input"] == [_FIX["clause_1"], _FIX["clause_2"]]
        assert not tts_release.is_set()
        assert len(her._voice_tasks) == 1
    finally:
        tts_release.set()

    await asyncio.gather(*list(her._voice_tasks))
    assert not her._voice_tasks
    voiced = [m for m in link.sent if m["type"] == "her" and "opus" in m]
    assert len(voiced) == 1 and voiced[0]["ms"] == 500


async def test_multi_segment_turn_audio_merges_until_speech_done_and_cancels_missing_voice(her):
    phone, link = Device(b"multi001", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)
    link.on_message({"type": "hello", "app": "open", "voice_replies": True})

    her._reply({"turn_id": 42, "text": _FIX["clauses_123"], "source": "auto", "voiced": True}, True)
    entry = her._turns[42]
    missing_handle = entry.missing_handle
    assert missing_handle is not None and not missing_handle.cancelled()

    for sid, samples in ((101, 12800), (102, 19200), (103, 16000)):  # 0.4s + 0.6s + 0.5s @ 32kHz = 1.5s
        her._audio_start({"stream_id": sid, "turn_id": 42, "sample_rate": 32000, "channels": 1})
        her._audio_chunk(sid, np.full(samples, 200, dtype=np.int16).tobytes())
        her._audio_end(sid, True)
        if sid == 101:
            assert missing_handle.cancelled()
            her._missing_voice(42, "happy")
            await asyncio.sleep(0)
            assert not her.client.asked
        assert [m for m in link.sent if m["type"] == "her" and "opus" in m] == []

    her._speech_done(42)
    await asyncio.gather(*her._voice_tasks)
    await asyncio.sleep(0)
    voiced = [m for m in link.sent if m["type"] == "her" and "opus" in m]
    assert len(voiced) == 1
    assert voiced[0]["rev"] == 2 and voiced[0]["ms"] == 1500
    assert 42 not in her._turns
    assert not any(method == "tts" for method, _ in her.client.asked)


@pytest.mark.parametrize("done_before_last_end", [False, True])
async def test_slow_cpu_segments_send_one_complete_voice_on_audio_done(her, done_before_last_end):
    phone, link = Device(b"slowcpu1", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)
    link.on_message({"type": "hello", "app": "open", "voice_replies": True})
    started = her.loop.time()
    her._reply({"turn_id": 43, "text": _FIX["five_clauses"], "source": "auto", "voiced": True}, True)
    entry = her._turns[43]
    assert entry.missing_handle.when() >= started + 45

    # Build distinct PCM buffers matching five clauses and check timer deadlines without sleeping.
    segments = [np.full(ms * 32, i * 100, dtype=np.int16).tobytes()
                for i, ms in enumerate((4520, 3000, 4790, 2590, 6520), 1)]
    for sid, pcm in enumerate(segments, 1):
        previous = entry.flush_handle
        her._audio_start({"stream_id": sid, "turn_id": 43, "sample_rate": 32000, "channels": 1})
        if previous is not None:
            assert previous.cancelled()
        her._audio_chunk(sid, pcm)
        if done_before_last_end and sid == len(segments):
            her._speech_done(43)
            assert not her._voice_tasks
        ended = her.loop.time()
        her._audio_end(sid, True)
        if not done_before_last_end or sid < len(segments):
            assert entry.flush_handle.when() >= ended + 30
            assert not her._voice_tasks

    if not done_before_last_end:
        her._speech_done(43)
    assert 43 not in her._turns and len(her._voice_tasks) == 1
    assert entry.pcm == b"".join(segments)
    await asyncio.gather(*her._voice_tasks)
    voiced = [m for m in link.sent if m["type"] == "her" and "opus" in m]
    assert len(voiced) == 1 and voiced[0]["ms"] == 21420


async def test_turn_voice_tail_timer_flushes_without_speech_done_and_keeps_early_segment(her, monkeypatch):
    monkeypatch.setattr("mobile.her.TURN_VOICE_TAIL_SECONDS", 0.05)
    phone, link = Device(b"tail0001", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)
    link.on_message({"type": "hello", "app": "open", "voice_replies": True})

    # 1. Without reply.audio_done, tail timer packs segments; starting segment 2 resets it.
    her._reply({"turn_id": 51, "text": _FIX["auto_pack"], "source": "auto", "voiced": True}, True)
    her._audio_start({"stream_id": 201, "turn_id": 51, "sample_rate": 32000, "channels": 1})
    her._audio_chunk(201, np.full(9600, 150, dtype=np.int16).tobytes())   # 0.3s
    her._audio_end(201, True)
    her._audio_start({"stream_id": 202, "turn_id": 51, "sample_rate": 32000, "channels": 1})
    await asyncio.sleep(0.08)                                              # Past 0.05s, while 202 is still recording
    assert [m for m in link.sent if m["type"] == "her" and "opus" in m] == []
    her._audio_chunk(202, np.full(16000, 150, dtype=np.int16).tobytes())  # 0.5s
    encoded = asyncio.Event()
    encode = her._encode_and_keep_turn_voice

    async def observe_encoding(*args, **kwargs):
        await encode(*args, **kwargs)
        encoded.set()

    monkeypatch.setattr(her, "_encode_and_keep_turn_voice", observe_encoding)
    her._audio_end(202, True)
    await asyncio.wait_for(encoded.wait(), 3.0)
    voiced = [m for m in link.sent if m["type"] == "her" and "opus" in m]
    assert len(voiced) == 1 and voiced[0]["ms"] == 800
    assert 51 not in her._turns

    # 2. First audio arrives before reply.final; later audio and audio_done arrive after and still coalesce.
    her._audio_start({"stream_id": 301, "turn_id": 52, "sample_rate": 32000, "channels": 1})
    her._audio_chunk(301, np.full(16000, 120, dtype=np.int16).tobytes())  # 0.5s
    her._audio_end(301, True)
    her._reply({"turn_id": 52, "text": _FIX["early_clause"], "source": "auto", "voiced": True}, True)
    her._audio_start({"stream_id": 302, "turn_id": 52, "sample_rate": 32000, "channels": 1})
    her._audio_chunk(302, np.full(16000, 120, dtype=np.int16).tobytes())  # 0.5s
    her._audio_end(302, True)
    her._speech_done(52)
    await asyncio.gather(*her._voice_tasks)
    voiced = [m for m in link.sent if m["type"] == "her" and "opus" in m]
    assert len(voiced) == 2 and voiced[-1]["text"] == _FIX["early_clause"] and voiced[-1]["ms"] == 1000
    assert 52 not in her._turns
    assert not any(method == "tts" for method, _ in her.client.asked)


async def test_life_state_location_sanitizes_valid_and_blocks_invalid_coordinates(her):
    phone, link = Device(b"loc00001", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)

    # 1. Valid coordinates/fields: trim whitespace, truncate long strings, keep positive accuracy_m.
    long_district = _FIX["xihu_district"] + "x" * 100
    link.on_message({
        "type": "life_state",
        "ts": 1733603000.5,
        "location": {
            "lat": 30.2741,
            "lon": 120.1551,
            "city": _FIX["city_padded"],
            "district": f" {long_district} ",
            "admin_area": _FIX["province_padded"],
            "country": _FIX["country_padded"],
            "accuracy_m": 65.5,
            "source": " iphone_gps ",
            "ignored_extra": "drop-me",
        },
    })
    # 2. Boundary coordinates valid; drop non-positive/non-finite accuracy_m and blank strings.
    link.on_message({
        "type": "life_state",
        "ts": 1733603010.0,
        "location": {
            "lat": -90,
            "lon": 180,
            "city": "   ",
            "accuracy_m": 0.0,
            "source": "iphone_gps",
        },
    })
    # 3. Reject invalid coordinates (out of range, NaN, Inf, bool, string, missing field, non-dict).
    for bad_loc in (
        {"lat": 90.0001, "lon": 120.0},
        {"lat": -90.5, "lon": 120.0},
        {"lat": 30.0, "lon": 180.1},
        {"lat": 30.0, "lon": -180.1},
        {"lat": float("nan"), "lon": 120.0},
        {"lat": 30.0, "lon": float("inf")},
        {"lat": float("-inf"), "lon": 120.0},
        {"lat": True, "lon": 120.0},
        {"lat": 30.0, "lon": False},
        {"lat": "30.27", "lon": 120.15},
        {"lat": 30.27},
        "hangzhou",
    ):
        link.on_message({"type": "life_state", "ts": 1733603020.0, "location": bad_loc})
    # 4. Invalid location with valid device: drop only location without affecting valid fields.
    link.on_message({
        "type": "life_state",
        "ts": 1733603030.0,
        "location": {"lat": float("nan"), "lon": 120.15, "city": _FIX["city"]},
        "device": {"charging": True},
    })
    await settle()

    assert her.client.asked == [
        ("mobile.life_state", {
            "session": phone.dev.hex(),
            "character": her.character,
            "ts": 1733603000.5,
            "location": {
                "lat": 30.2741,
                "lon": 120.1551,
                "city": _FIX["city"],
                "district": long_district[:64],
                "admin_area": _FIX["province"],
                "country": _FIX["country"],
                "accuracy_m": 65.5,
                "source": "iphone_gps",
            },
        }),
        ("mobile.life_state", {
            "session": phone.dev.hex(),
            "character": her.character,
            "ts": 1733603010.0,
            "location": {
                "lat": -90.0,
                "lon": 180.0,
                "source": "iphone_gps",
            },
        }),
        ("mobile.life_state", {
            "session": phone.dev.hex(),
            "character": her.character,
            "ts": 1733603030.0,
            "device": {"charging": True},
        }),
    ]




async def test_tts_timeout_cancels_same_request(her):
    requests = []

    def timeout(method, body, timeout):
        requests.append((method, body))
        if method == "tts":
            raise WifeError("timeout", 504)

    her.client.request = timeout
    await her._voice({"text": _FIX["there"]}, [], "happy")
    assert [m for m, _ in requests] == ["tts", "tts.cancel"]
    assert requests[0][1]["request_id"] == requests[1][1]["request_id"]

async def test_done_without_pcm_fetches_exact_turn_once(her):
    phone, link = Device(b"cache001", "phone", bytes(32), 0), session()
    her.connected(link, phone)
    link.on_message({"type": "hello", "app": "open", "voice_replies": True})
    her._reply({"turn_id": 82, "text": _FIX["morning"], "voiced": True}, True)
    her._speech_done(82)
    her._missing_voice(82, None)
    await asyncio.gather(*her._voice_tasks)
    assert [body["turn_id"] for method, body in her.client.asked if method == "tts"] == [82]
    assert link.sent[-1]["opus"]


async def test_usb_relay_streams_mobile_input_and_archives_same_pcm_without_second_tts(her):
    phone, link = Device(b"usbr0001", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)
    link.on_message({"type": "hello", "app": "open", "voice_replies": True})

    path = NS(wire=NS(device=phone))
    streams = {}

    def audio_start(body):
        streams[body["stream_id"]] = path
        return path

    her.relay = NS(
        active=path,
        streams=streams,
        audio_start=audio_start,
        audio_chunk=lambda *_: None,
        audio_end=lambda sid, _: streams.pop(sid, None),
    )

    orig_request = her.client.request

    def input_with_stream(method, body=None, *, upload=None, timeout=None):
        resp = orig_request(method, body, upload=upload, timeout=timeout)
        if method == "input":
            resp["turn_id"] = 301
            her.loop.call_soon_threadsafe(
                her._audio_start,
                {"stream_id": 88, "turn_id": 301, "kind": "relay", "sample_rate": 44100, "channels": 2},
            )
            stereo = np.zeros((22050, 2), dtype=np.int16)
            her.loop.call_soon_threadsafe(her._audio_chunk, 88, stereo.tobytes())
            her.loop.call_soon_threadsafe(her._audio_end, 88, True)
            her.loop.call_soon_threadsafe(her._speech_done, 301)
        return resp

    her.client.request = input_with_stream
    link.on_message({"type": "say", "id": "u-usb-1", "character": her.character, "text": _FIX["listening"]})
    await settle()
    if her._voice_tasks:
        await asyncio.gather(*her._voice_tasks)
    await asyncio.sleep(0)

    input_reqs = [body for method, body in her.client.asked if method == "input"]
    assert len(input_reqs) == 1
    assert input_reqs[0]["present"] is True and input_reqs[0]["voice"] is True
    assert not any(method == "tts" for method, _ in her.client.asked)
    voice_items = [m for m in link.sent if m.get("type") == "her" and "opus" in m]
    assert len(voice_items) == 1
    assert voice_items[0]["relay_stream"] == 88
    assert voice_items[0]["ms"] == 500


async def test_his_message_gets_immediate_got_receipt_before_reply_finishes(her):
    import threading

    phone, link = Device(b"ack00001", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)
    gate = threading.Event()
    got_event = asyncio.Event()
    orig_request = her.client.request

    def slow_input(method, body=None, *, upload=None, timeout=None):
        if method == "input":
            gate.wait(5)
        return orig_request(method, body, upload=upload, timeout=timeout)

    def capture(msg):
        link.sent.append(msg)
        if msg.get("type") == "got" and "m-ack-1" in (msg.get("ids") or []):
            got_event.set()

    her.client.request = slow_input
    link.message = capture
    link.on_message({"type": "say", "id": "m-ack-1", "t": 1, "character": her.character, "text": _FIX["there"]})
    try:
        await asyncio.wait_for(got_event.wait(), 2)
        assert not [m for m in link.sent if m.get("type") == "her"]
    finally:
        gate.set()
    await settle()
    assert any(m.get("type") == "her" and m.get("text") == _FIX["welcome_back"] for m in link.sent)


async def test_wifi_clause_end_streams_voice_part_and_archives_full_opus(her):
    phone, link = Device(b"wifi0001", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)
    link.on_message({"type": "hello", "app": "open", "voice_replies": True})

    her._reply({"turn_id": 77, "text": _FIX["sent_1"], "source": "auto", "voiced": True}, False)
    her._audio_start({"stream_id": 11, "turn_id": 77, "sample_rate": 32000, "channels": 1})
    her._audio_chunk(11, np.full(16000, 300, dtype=np.int16).tobytes())
    her._audio_end(11, True)
    her._clause_end({"turn_id": 77, "text": _FIX["sent_1"], "ok": True})
    await asyncio.gather(*list(her._voice_tasks))

    parts = [m for m in link.sent if m.get("type") == "voice_part"]
    assert len(parts) == 1
    assert parts[0]["turn"] == 77 and parts[0]["text"] == _FIX["sent_1"] and parts[0]["opus"]

    her._reply({"turn_id": 77, "text": _FIX["sent_12"], "source": "auto", "voiced": True}, True)
    her._audio_start({"stream_id": 12, "turn_id": 77, "sample_rate": 32000, "channels": 1})
    her._audio_chunk(12, np.full(16000, 300, dtype=np.int16).tobytes())
    her._audio_end(12, True)
    her._clause_end({"turn_id": 77, "text": _FIX["sent_12"], "ok": True})
    her._speech_done(77)
    await asyncio.gather(*list(her._voice_tasks))

    parts = [m for m in link.sent if m.get("type") == "voice_part"]
    assert len(parts) == 2 and parts[1]["text"] == _FIX["sent_12"]
    her_items = [m for m in link.sent if m.get("type") == "her"]
    assert [m["rev"] for m in her_items] == [1, 2]
    assert her_items[1]["turn"] == 77 and her_items[1]["ms"] == 1000


def conversation_phone(her):
    device, link = Device(b"onlytest", "phone", bytes(32), 0), session()
    her.name, her.character = "A", "A"
    her.connected(link, device)
    phone = her.phones[device.dev]
    phone.app = "open"
    return phone, link


@pytest.mark.parametrize("rate,frames,parts", [(48000, 4800, 1), (48000, 5280, 1),
                                               (44100, 4851, 1), (48000, 5280, 10)])
async def test_call_drains_partial_pcm_and_pads_only_the_end_of_speech(her, rate, frames, parts):
    phone, link = conversation_phone(her)
    packets, played = [], []
    done = asyncio.Event()

    def finish(sid):
        played.append(sid)
        her._played(sid)
        if len(played) == parts:
            done.set()

    output = VoiceOut(packets.append, finish, channels=2)
    her.call = Call(phone, True, output)
    for sid, pcm in enumerate(np.array_split(np.full((frames, 2), 900, dtype="<i2"), parts), 1):
        her._audio_start({"stream_id": sid, "turn_id": 97, "sample_rate": rate, "channels": 2,
                          "turn_stream": parts == 1, "session": phone.device.dev.hex()})
        her._audio_chunk(sid, pcm.tobytes())
        her._audio_end(sid, True)
    her._speech_done(97)
    runner = asyncio.create_task(output.run())
    try:
        await asyncio.wait_for(done.wait(), 2)
        assert not output.pending and not output._pcm and not output._ends and not her._stream_turns
        assert played == list(range(1, parts + 1))
        assert [m["on"] for m in link.sent if m["type"] == "speech"] == [True, False]
        assert 0 <= len(packets) * FRAME - round(frames * 48000 / rate) <= FRAME
        assert output._sent == output._queued == round(frames * 48000 / rate) * 4
    finally:
        runner.cancel()
        await asyncio.gather(runner, return_exceptions=True)


async def test_call_cancel_discards_only_its_voice_and_keeps_bed(her):
    phone, link = conversation_phone(her)
    voice = VoiceOut(lambda _: None, her._played, channels=2)
    her.call = Call(phone, True, voice)
    voice.start_bed(50, 48000, 2, 0.14)
    voice.chunk(50, bytes(960 * 4 * 6))
    for sid, turn in [(51, 100), (52, 101)]:
        her._audio_start({"stream_id": sid, "turn_id": turn, "sample_rate": 48000, "channels": 2})
        pcm = np.full(480 * 2, sid, dtype="<i2").tobytes()
        for data in (pcm[:3], pcm[3:10], pcm[10:]):
            her._audio_chunk(sid, data)
        her._audio_end(sid, True)
    her._cancel_reply(100)
    her._audio_start({"stream_id": 53, "turn_id": 100})
    assert voice.pending == {52} and 53 not in her._streams
    assert voice.bed_sid == 50 and len(voice._bed) == 960 * 4 * 6
    assert np.all(np.frombuffer(voice._pcm, dtype="<i2") == 52)
    voice._finished(52)
    her._speech_done(101)
    assert [m["turn"] for m in link.sent if m["type"] == "speech" and not m["on"]] == [100, 101]


async def test_character_push_precedes_first_reply_and_outlives_old_health(her, monkeypatch):
    import threading

    phone, link = conversation_phone(her)
    callbacks = {}
    her.client.on = callbacks.__setitem__
    her.client.health = lambda: {"character":"A","name":"A","awake":True}
    monkeypatch.setattr(Client, "from_binding", lambda *a, **kw: her.client)
    her._subscribe()
    assert "character.changed" in her.client.subscribed[-1]["topics"]
    started, resume = asyncio.Event(), threading.Event()

    def old_health():
        her.loop.call_soon_threadsafe(started.set)
        assert resume.wait(3)
        return {"character":"A","name":"A","awake":True}

    her.client.health = old_health
    poll = her._refresh()
    await asyncio.wait_for(started.wait(), 2)
    try:
        callbacks["character.changed"]({"character":"B","name":"B","awake":True,
                                        "sensory_gates":{"camera":False}})
        base = {"source":"desktop","turn_id":108,"character":"B","voice_allowed":False}
        callbacks["reply.delta"]({**base,"text":"B1"})
        callbacks["reply.final"]({**base,"text":"B2","follow_beat":True})
        callbacks["reply.final"]({**base,"character":"A","text":"STALE","turn_id":107})
        await asyncio.sleep(0)
        assert her.character == "B"
        events = [m for m in link.sent if m["type"] in ("state","reply") and m.get("character") == "B"]
        assert [e["type"] for e in events] == ["state","reply","reply"]
        assert events[-1]["follow_beat"] and events[-1]["final"]
        assert [m["text"] for m in phone.outbox.waiting()] == ["B2"]
    finally:
        resume.set()
        await poll
    assert her.character == "B" and her._state()["name"] == "B"


async def test_missed_character_push_is_confirmed_before_replaying_the_waiting_reply(her):
    phone, link = conversation_phone(her)
    health = {"character":"A", "name":"A", "awake":True}
    her.client.health = health.copy
    her.client.close = lambda: None
    her.start()
    try:
        await asyncio.sleep(0)
        await her._poll
        health.update(character="B", name="B")
        base = {"character":"B", "source":"desktop", "turn_id":50, "voice_allowed":False}
        her._reply({**base, "text":"B1"}, False)
        her._reply({**base, "text":"B12"}, True)
        await her._poll
        await asyncio.sleep(0)
        assert her.character == "B"
        assert [m["text"] for m in link.sent if m["type"] == "reply"] == ["B1", "B12"]
        her._reply({**base, "turn_id":49, "character":"A", "text":"OLD"}, True)
        await her._poll
        await asyncio.sleep(0)
        assert her.character == "B" and [m["text"] for m in phone.outbox.waiting()] == ["B12"]
    finally:
        her.stop()


async def test_switch_back_while_old_talk_is_busy_merges_the_saved_inbox_immediately(her):
    phone, _ = conversation_phone(her)
    saved = {"type":"say","id":"a1","character":"A","text":"A1","t":10}
    other = {"type":"say","id":"b1","character":"B","text":"B1","t":20}
    assert phone.outbox.enqueue(saved) and phone.outbox.enqueue(other)
    her.character = "B"
    phone.talked.append(other)
    async with her._answer_lock:
        worker = asyncio.create_task(her._talk(phone))
        await asyncio.sleep(0)
        her._character_changed({"character":"A","name":"A","awake":True})
        her._character_changed({"character":"A","name":"A","awake":True})
    await asyncio.wait_for(worker, 2)
    assert [req["msg_id"] for method, req in her.client.asked if method == "input"] == ["a1"]
    assert phone.outbox.seen("a1") and phone.outbox.incoming() == [other]
    assert not phone.talked and not phone.resume_on_pop


@pytest.mark.parametrize("end_before_playback", [True, False])
async def test_two_beats_keep_call_speaking_through_pause(her, end_before_playback):
    phone, link = conversation_phone(her)
    voice = VoiceOut(lambda _: None, her._played, channels=2)
    her.call = Call(phone, True, voice)
    speech = lambda: [m["on"] for m in link.sent if m["type"] == "speech"]
    for sid in (11, 12):
        her._audio_start({"stream_id":sid,"turn_id":100,"turn_stream":True,"sample_rate":48000,"channels":2})
        her._audio_end(sid, True)
        if sid == 12 and end_before_playback:
            her._speech_done(100)
        assert speech() == [True]
        voice._finished(sid)
        if sid == 11:
            assert not voice.pending and speech() == [True]
    her._speech_done(100)
    her._speech_done(100)
    assert speech() == [True,False] and not her._call_turns
    assert not her.call.speaking


async def test_cancel_in_beat_pause_does_not_wait_for_a_missing_second_stream(her):
    phone, link = conversation_phone(her)
    voice = VoiceOut(lambda _: None, her._played, channels=2)
    her.call = Call(phone, True, voice)
    her._audio_start({"stream_id":1,"turn_id":3,"turn_stream":True})
    her._audio_end(1, True)
    voice._finished(1)
    her._cancel_reply(3)
    her._speech_done(3)
    assert [m["on"] for m in link.sent if m["type"] == "speech"] == [True,False]
    assert not her._call_turns and not her.call.speaking


async def test_role_change_under_answer_lock_keeps_the_original_inbox(her):
    phone, link = conversation_phone(her)
    item = dict(id="lock", type="say", text="A01", character="A", her="A", t=1770000000000)
    async with her._answer_lock:
        her._enqueue(phone, item)
        await asyncio.sleep(0)
        her._sync_health(dict(name="B", character="B", awake=True), her._state())
    await asyncio.sleep(0)
    assert not her.client.asked and not phone.outbox.seen("lock")
    assert phone.outbox.incoming() == [item]
    assert not [m for m in link.sent if m["type"] == "her"]
    her._sync_health(dict(name="A", character="A", awake=True), her._state())
    await settle()
    assert [b["character"] for m, b in her.client.asked if m == "input"] == ["A"]
    assert not phone.outbox.incoming() and phone.outbox.seen("lock")


@pytest.mark.parametrize("late", [False, True])
async def test_wait_and_final_share_one_translated_message(her, late):
    phone, link = conversation_phone(her)
    final = {"source": ADDON_ID, "turn_id": 810, "session": phone.device.dev.hex(), "character": "A",
             "text": "ZH1\nZH2", "follow_beat": True, "pause_ms": 850, "voice_allowed": True}

    def answer(method, body, **kwargs):
        assert method == "input" and body["voice"] is False
        if not late:
            her.loop.call_soon_threadsafe(her._reply, final, True)
        return {"accepted": True, "turn_id": 810, "reply": "RAW1\nRAW2", "voice_allowed": True}

    her.client.request = answer
    await her._answer(phone, dict(id="a", type="say", t=1, character="A", text="U810"))
    if late:
        her._reply(final, True)
    await asyncio.sleep(0)
    her._reply(final, True)
    saved = phone.outbox.waiting()
    assert [item["text"] for item in saved] == ["ZH1\nZH2"]
    assert len([m for m in link.sent if m["type"] == "her"]) == 1
    phone.outbox.got([{"id": saved[0]["id"], "rev": saved[0].get("rev", 1)}])
    her._reply(final, True)
    assert not phone.outbox.waiting()


@pytest.mark.parametrize("last", ["A", "B", "A\nB"])
async def test_first_and_follow_beat_are_one_message(her, last):
    phone, link = conversation_phone(her)
    first = {"source": "desktop", "turn_id": 23, "text": "A", "delta": "A"}
    her._reply(first, True)
    her._reply(first, False)
    her._reply({**first, "text": "B", "delta": "B", "follow_beat": True}, False)
    final = {"source": "desktop", "turn_id": 23, "text": last, "follow_beat": True}
    her._reply(final, True)
    her._reply(final, True)
    await asyncio.sleep(0)
    assert [item["text"] for item in phone.outbox.waiting()] == ["A\nB"]
    assert len([m for m in link.sent if m["type"] == "her"]) == 1


async def test_phone_original_time_and_length_limit(her):
    phone, link = conversation_phone(her)
    for t, size in enumerate((2001, 8000, 8001), 1770000000000):
        her._enqueue(phone, dict(type="say", id=str(t), t=t, character="A", text="9" * size))
    await settle()
    assert [(len(b["text"]), b["t"]) for m, b in her.client.asked if m == "input"] == [
        (2001, 1770000000000), (8000, 1770000000001)]
    assert [m["reason"] for m in link.sent if m["type"] == "input_error"] == ["too_long"]
    assert not phone.outbox.incoming()


@pytest.mark.parametrize("status", [403, 503])
async def test_permission_rejection_or_temporary_failure_never_retranscribes(her, monkeypatch, status):
    phone, link = conversation_phone(her)
    requests = []
    recovered = False

    def endpoint(method, body, **kwargs):
        requests.append(method)
        if method == "stt":
            return {"master": True, "text": "T1"}
        assert method == "input" and body["msg_id"] == "r01" and body["text"] == "T1"
        if not recovered:
            raise WifeError("ERR", status)
        return {"accepted": True, "reply": "OK", "turn_id": 27, "voice_allowed": False}

    her.client.request = endpoint
    monkeypatch.setattr("mobile.her.his_recording", lambda _: bytes(3200))
    wait = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda _: wait(0))
    item = dict(id="r01", type="voice", opus="X", t=1770000000000, character="A", her="A")
    phone.outbox.enqueue(item)
    phone.talked.append(item)
    await her._talk(phone)
    assert requests.count("stt") == 1
    assert requests.count("input") == (1 if status == 403 else 3)
    assert bool(phone.outbox.incoming()) == (status == 503)
    recovered = True
    her._sync_health(dict(name="A", character="A", awake=True), her._state())
    await wait(0.1)
    assert requests.count("stt") == 1
    assert requests.count("input") == (1 if status == 403 else 4)
    assert [m["reason"] for m in link.sent if m["type"] == "input_error"] == (["forbidden"] if status == 403 else [])
    waits = [m for m in link.sent if m["type"] == "input_wait"]
    assert [m["waiting"] for m in waits] == ([True, False] if status == 503 else [])
    assert all(m["id"] == "r01" and m["character"] == "A" for m in waits)
    assert not phone.delayed
    assert not phone.outbox.incoming() and phone.outbox.seen("r01") and not phone.transcribed
    assert len(phone.outbox.waiting()) == int(status == 503)


async def test_mobile_final_attaches_early_pcm_to_the_same_phone_once(her):
    phone, link = conversation_phone(her)
    phone.voice_replies = True
    sid, turn = 31, 73
    her._audio_start({"stream_id": sid, "turn_id": turn, "sample_rate": 48000, "channels": 2})
    her._audio_chunk(sid, np.full(9600, 90, dtype="<i2").tobytes())
    her._audio_end(sid, True)
    her._speech_done(turn)
    final = {"source": ADDON_ID, "turn_id": turn, "session": phone.device.dev.hex(), "character": "A",
             "text": "FINAL", "proactive": True, "voiced": True, "subtitle_unavailable": False}
    her._reply(final, True)
    her._reply(final, True)
    await asyncio.gather(*her._voice_tasks)
    saved = [v for v in link.sent if v["type"] == "her"]
    assert [v["rev"] for v in saved] == [1, 2]
    assert saved[0]["id"] == saved[1]["id"] and saved[1]["ms"] == 100
    assert not her.client.asked and not her._turns


async def test_cancelled_wait_and_late_binary_cannot_restart_a_turn(her):
    phone, link = conversation_phone(her)
    her._cancel_reply(91)
    her.client.request = lambda *a, **k: {"accepted": True, "reply": "RAW", "turn_id": 91,
                                           "subtitle_unavailable": False, "voice_allowed": True}
    await her._answer(phone, dict(id="cancel", type="say", text="Q", character="A", voice=True))
    her._reply({"source": ADDON_ID, "turn_id": 91, "session": phone.device.dev.hex(), "text": "RAW"}, True)
    her._audio_start({"stream_id": 92, "turn_id": 91, "turn_stream": True})
    her._audio_start({"stream_id": 93, "turn_id": 94, "turn_stream": True})
    assert not her._streams and not her._turns and not her._voice_tasks
    assert not phone.outbox.waiting() and not [v for v in link.sent if v["type"] == "her"]


async def test_ui_lang_syncs_from_health_and_live_desktop_event(her):
    phone, link = Device(b"lang0001", "iPhone", b"k" * 32, 0), session()
    her.connected(link, phone)
    assert "ui_lang" not in link.sent[-1]
    assert "ui_lang.changed" in her._subscription()["topics"]

    her._sync_health({"name": _FIX["her"], "ui_lang": "zh"}, her._state())
    assert link.sent[-1]["type"] == "state"
    assert link.sent[-1]["ui_lang"] == "zh"

    # Live desktop UI language switch pushes immediately without waiting for poll or reconnect.
    her._ui_lang_changed({"ui_lang": "ja"})
    assert link.sent[-1]["type"] == "state"
    assert link.sent[-1]["ui_lang"] == "ja"

    # Duplicate events and invalid/empty payloads must not re-broadcast.
    count = len(link.sent)
    her._ui_lang_changed({"ui_lang": "ja"})
    her._ui_lang_changed({"ui_lang": ""})
    her._ui_lang_changed("   ")
    her._ui_lang_changed(123)
    assert len(link.sent) == count

    # Health poll update also broadcasts when ui_lang changes.
    her._sync_health({"name": _FIX["her"], "ui_lang": "en"}, her._state())
    assert link.sent[-1]["type"] == "state"
    assert link.sent[-1]["ui_lang"] == "en"


async def test_messages_without_canonical_character_or_id_are_rejected_fail_closed(her):
    phone, link = Device(b"strict01", "iPhone", b"k" * 32, 0), session()
    her.name = _FIX["char_a"]
    her.character = "char_canonical"
    her.connected(link, phone)

    # Missing character even when name matches, blank character, and blank id must all be rejected.
    link.on_message({"type": "say", "id": "m1", "t": 1, "her": _FIX["char_a"], "text": _FIX["hi"]})
    link.on_message({"type": "say", "id": "m2", "t": 2, "character": "   ", "her": _FIX["char_a"], "text": _FIX["hi"]})
    link.on_message({"type": "say", "id": "   ", "t": 3, "character": "char_canonical", "text": _FIX["hi"]})
    await settle()
    assert her.client.asked == []
    assert not any(m["type"] == "got" for m in link.sent)


