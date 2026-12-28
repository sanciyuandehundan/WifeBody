"""Wave 15E (P0-11): photo VLM description non-empty formatting and empty fallback without dangling colon."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from wife_addon import WifeError

from mobile.her import Her
from mobile.store import Device

_FIX = json.loads((Path(__file__).with_name("fixtures") / "test_wave15e_her_vlm.json").read_text(encoding="utf-8"))


class FakeWifeVlm:
    def __init__(self, see_response=None, *, raise_error: bool = False) -> None:
        self.asked: list[tuple[str, dict | None]] = []
        self.uploads: list[tuple[str, bytes]] = []
        self.see_response = {"text": _FIX["default_see"]} if see_response is None else see_response
        self.raise_error = raise_error

    def request(self, method, body=None, *, upload=None, timeout=None):
        self.asked.append((method, body))
        if upload is not None:
            self.uploads.append((method, upload))
        if method == "see":
            if self.raise_error:
                raise WifeError("vision unavailable", status=503)
            return self.see_response
        if method == "input":
            return {"accepted": True, "reply": _FIX["reply_saw"], "emotion": "happy"}
        if method in ("mobile.camera", "mobile.biometrics", "mobile.health", "mobile.life_state"):
            return {"ok": True}
        raise AssertionError(f"unexpected method: {method}")

    def subscribe(self, **options):
        pass

    def playback_finished(self, stream_id, played):
        pass


def make_session():
    sent = []
    return NS(closed=False, sent=sent, got={"pkg": 1}, message=sent.append, ping_every=5, audio=lambda frame: None)


async def wait_settle():
    for _ in range(25):
        await asyncio.sleep(0.01)


def format_photo_seen_sync(text: str | None) -> str:
    """Sync contract helper mirroring non-empty image description check in Her._answer."""
    desc = (text or "").strip()
    return f"{_FIX['seen_prefix']}{desc}" if desc else _FIX["seen_empty"]


def test_sync_photo_description_non_empty_and_empty_no_dangling_colon():
    assert format_photo_seen_sync(_FIX["sample_desc_1"]) == f"{_FIX['seen_prefix']}{_FIX['sample_desc_1']}"
    assert format_photo_seen_sync(_FIX["sample_desc_2"]) == f"{_FIX['seen_prefix']}{_FIX['sample_desc_2_clean']}"
    for empty_val in ("", "   ", "\n\t  ", None):
        line = format_photo_seen_sync(empty_val)
        assert line == _FIX["seen_empty"]
        assert not line.endswith(_FIX["fw_colon"]) and not line.endswith(":")


async def test_photo_with_non_empty_vlm_description_formats_clean_seen(tmp_path):
    her = Her(tmp_path / "chat")
    her.client = FakeWifeVlm({"text": _FIX["sample_vlm_text"]})
    her.awake = True

    phone = Device(b"w15epho1", "iPhone", b"k" * 32, 0)
    link = make_session()
    her.connected(link, phone)
    link.on_message({"type": "photo", "id": "p_non_empty", "t": 1, "jpeg": "AAAA", "text": _FIX["caption_pretty"]})
    await wait_settle()

    input_calls = [body for method, body in her.client.asked if method == "input"]
    assert len(input_calls) == 1
    assert input_calls[0]["text"] == f"{_FIX['photo_prefix']}{_FIX['caption_pretty']}"
    assert input_calls[0]["seen"] == [f"{_FIX['seen_prefix']}{_FIX['sample_vlm_clean']}"]
    assert not input_calls[0]["seen"][0].endswith(_FIX["fw_colon"])


@pytest.mark.parametrize("see_payload", [{"text": ""}, {"text": "   \n\t "}, {"text": None}, {}])
async def test_photo_with_empty_or_sanitized_vlm_return_has_zero_dangling_colon(tmp_path, see_payload):
    her = Her(tmp_path / "chat")
    her.client = FakeWifeVlm(see_payload)
    her.awake = True

    phone = Device(b"w15epho2", "iPhone", b"k" * 32, 0)
    link = make_session()
    her.connected(link, phone)
    link.on_message({"type": "photo", "id": "p_empty", "t": 2, "jpeg": "AAAA", "text": _FIX["caption_look"]})
    await wait_settle()

    input_calls = [body for method, body in her.client.asked if method == "input"]
    assert len(input_calls) == 1
    assert input_calls[0]["text"] == f"{_FIX['photo_prefix']}{_FIX['caption_look']}"
    assert input_calls[0]["seen"] == [_FIX["seen_empty"]]
    seen_line = input_calls[0]["seen"][0]
    assert _FIX["fw_colon"] not in seen_line and ":" not in seen_line
    assert not seen_line.endswith(_FIX["fw_colon"]) and not seen_line.endswith(":")


async def test_photo_when_see_raises_wife_error_preserves_unavailable_fallback_without_dangling_colon(tmp_path):
    her = Her(tmp_path / "chat")
    her.client = FakeWifeVlm(raise_error=True)
    her.awake = True

    phone = Device(b"w15epho3", "iPhone", b"k" * 32, 0)
    link = make_session()
    her.connected(link, phone)
    link.on_message({"type": "photo", "id": "p_err", "t": 3, "jpeg": "AAAA", "text": ""})
    await wait_settle()

    input_calls = [body for method, body in her.client.asked if method == "input"]
    assert len(input_calls) == 1
    assert input_calls[0]["text"] == _FIX["photo_prefix"]
    _m = json.loads((Path(__file__).resolve().parent.parent / "mobile" / "messages.json").read_text(encoding="utf-8"))
    assert input_calls[0]["seen"] == [_m["her"]["photo_seen_unavailable"]]
    assert not input_calls[0]["seen"][0].endswith(_FIX["fw_colon"])
