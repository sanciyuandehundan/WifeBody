import unittest
from scripts.latency_report import summarize


class TimingTest(unittest.TestCase):
    def test_microphone_endpoint_and_scheduler_are_separate(self):
        events = [
            ("audio_last_vad", 1000), ("audio_segment", 481000), ("audio_check", 482000),
            ("audio_endpoint", 616000), ("audio_queued", 618000), ("input", 622000),
            ("speech", 624000), ("tts_reference_ready", 710000), ("model_piece", 980000),
            ("content", 1040000), ("tts_start", 1190000), ("first_pcm", 1520000),
        ]
        rows = [dict(run="Q", turn=12, event=k, us=v, status="") for k, v in events]
        stats = summarize(reversed(rows))["groups"][0]["ms"]
        for name, expected in [
            ("last_vad_to_check", 481), ("check_to_endpoint", 134),
            ("capture_to_final_queue", 137), ("last_vad_to_final_queue", 617),
            ("final_queue_to_input", 4), ("input_to_speech", 2),
            ("speech_to_reference", 86), ("first_piece_to_tts", 210),
            ("first_piece_to_content", 60), ("content_to_first_pcm", 480),
            ("audio_end_to_first_pcm", 1039), ("last_vad_to_first_pcm", 1519),
        ]:
            self.assertEqual(stats[name]["median"], expected)

    def test_local_device_and_native_stages_use_their_own_clocks(self):
        stages = [
            "audio_last_vad", "audio_endpoint", "audio_queued", "input", "native_queued",
            "native_acquired", "native_prefill", "native_ready", "model_piece", "content",
            "tts_start", "tts_dry", "tts_stereo", "first_pcm", "first_pcm_ack",
            "device_write", "device_first_done",
        ]
        rows = [dict(run="L", turn=2, event=event, us=i * 1000, status="")
                for i, event in enumerate(stages)]
        data = summarize(reversed(rows))["groups"][0]["ms"]
        for name in ("native_queue_wait", "native_prompt_prepare", "native_prefill_and_checkpoint",
                     "native_ready_to_piece", "last_vad_to_endpoint", "endpoint_to_final_queue",
                     "content_to_tts", "tts_to_dry", "dry_to_stereo", "stereo_to_handoff",
                     "sink_call", "first_device_buffer"):
            self.assertEqual(data[name]["median"], 1)
        self.assertEqual(data["last_vad_to_first_buffer_done"]["median"], 16)
        self.assertEqual(data["handoff_to_device_write"]["median"], 2)

    def test_missing_stages_and_forwarding_are_visible(self):
        rows = []

        def stamp(turn, event, us, status="", run="A"):
            rows.append(dict(run=run, turn=turn, event=event, us=us, status=status))

        for turn in [1, 2, 3]:
            stamp(turn, "input", 500, "voice")
            stamp(turn, "route", 600, "mobile")
        stamp(1, "first_pcm", 5200, "forwarded")
        stamp(1, "first_end", 7500, "forwarded")
        stamp(1, "output_end", 7800, "forwarded")
        stamp(2, "first_pcm", 8000, "forwarded")
        stamp(2, "first_end", 12000, "full")
        stamp(2, "second_pcm", 1012000, "forwarded")
        stamp(2, "output_end", 1017000, "full")
        stamp(3, "output_end", 3500, "cancelled")
        stamp(1, "input", 0, "text", "B")
        self.assertEqual(len(summarize(rows)["groups"]), 2)
        group = summarize(reversed(rows), "A")["groups"][0]
        self.assertEqual(group["first_pcm_dest"], {"forwarded": 2})
        self.assertEqual(group["output_status"], {"full": 1, "cancelled": 1, "forwarded": 1})
        self.assertEqual(
            group["ms"]["input_to_first_pcm"],
            {"valid": 2, "missing": 1, "median": 6.1, "p95": 7.5, "max": 7.5},
        )
        self.assertEqual(group["ms"]["first_end_to_second_pcm"]["median"], 1000)
        self.assertIsNone(group["ms"]["input_to_speech"]["median"])
        self.assertNotIn("last_vad_to_first_pcm", group["ms"])


if __name__ == "__main__":
    unittest.main()
