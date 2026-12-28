from mobile.chat import Outbox
from mobile.voice import VoiceOut
from mobile.her import Her


def test_revision_and_bad_queue_entry(tmp_path):
    box = Outbox(tmp_path)
    box.put(dict(id="a", t=1, rev=2, her="A"))
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    box.got([{"id": "a", "rev": 1}])
    assert box.waiting()[0]["id"] == "a"
    box.got([{"id": "a", "rev": 2}])
    assert not box.waiting()


def test_cancel_one_queued_stream():
    voice = VoiceOut(lambda _: None, lambda _: None)
    voice._queue(1, b"AAAA")
    voice._queue(2, b"BBB")
    voice._queue(3, b"CC")
    voice._ends = [(4, 1), (7, 2), (9, 3)]
    voice.cancel(2)
    assert voice._pcm == b"AAAACC"
    assert voice._ends == [(4, 1), (6, 3)]


def test_keep_location_sample_time():
    loc = dict(lat=1, lon=2, sampled_at=123.5)
    assert Her._sanitize_location(loc)["sampled_at"] == 123.5
