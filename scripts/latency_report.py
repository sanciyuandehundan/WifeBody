"""Summarize turns.jsonl from WIFE_TIMING_DIR using fixed event labels and monotonic clocks.

A single log file may contain multiple process runs. Missing stages are preserved explicitly,
and forwarded audio is not counted as finished playback on the phone.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
from statistics import median

PAIRS = {
    "audio_end_to_input": ("audio_segment", "input"),
    "last_vad_to_check": ("audio_last_vad", "audio_check"),
    "check_to_endpoint": ("audio_check", "audio_endpoint"),
    "last_vad_to_endpoint": ("audio_last_vad", "audio_endpoint"),
    "endpoint_to_final_queue": ("audio_endpoint", "audio_queued"),
    "last_vad_to_final_queue": ("audio_last_vad", "audio_queued"),
    "last_vad_to_first_pcm": ("audio_last_vad", "first_pcm"),
    "last_vad_to_first_buffer_done": ("audio_last_vad", "device_first_done"),
    "capture_to_final_queue": ("audio_segment", "audio_queued"),
    "final_queue_to_input": ("audio_queued", "input"),
    "input_to_speech": ("input", "speech"),
    "native_queue_wait": ("native_queued", "native_acquired"),
    "native_prompt_prepare": ("native_acquired", "native_prefill"),
    "native_prefill_and_checkpoint": ("native_prefill", "native_ready"),
    "native_ready_to_piece": ("native_ready", "model_piece"),
    "first_piece_to_content": ("model_piece", "content"),
    "content_to_tts": ("content", "tts_start"),
    "tts_to_dry": ("tts_start", "tts_dry"),
    "dry_to_stereo": ("tts_dry", "tts_stereo"),
    "stereo_to_handoff": ("tts_stereo", "first_pcm"),
    "sink_call": ("first_pcm", "first_pcm_ack"),
    "handoff_to_device_write": ("first_pcm", "device_write"),
    "first_device_buffer": ("device_write", "device_first_done"),
    "content_to_first_pcm": ("content", "first_pcm"),
    "first_piece_to_tts": ("model_piece", "tts_start"),
    "speech_to_reference": ("speech", "tts_reference_ready"),
    "speech_to_first_piece": ("speech", "model_piece"),
    "input_to_content": ("input", "content"),
    "input_to_first_pcm": ("input", "first_pcm"),
    "audio_end_to_first_pcm": ("audio_segment", "first_pcm"),
    "first_end_to_second_pcm": ("first_end", "second_pcm"),
    "cancel_to_return": ("cancel", "cancel_return"),
    "cancel_to_output_end": ("cancel", "output_end"),
}


def stats(values: list[float], expected: int) -> dict:
    values.sort()
    count = len(values)
    return {
        "valid": count,
        "missing": expected - count,
        "median": round(median(values), 3) if count else None,
        "p95": round(values[math.ceil(count * 0.95) - 1], 3) if count else None,
        "max": round(values[-1], 3) if count else None,
    }


def summarize(rows, run_id: str | None = None) -> dict:
    turns = defaultdict(dict)
    for row in rows:
        if run_id is not None and row.get("run") != run_id:
            continue
        turn = turns[(row["run"], row["turn"])]
        event, at = row["event"], row["us"]
        if event not in turn or at < turn[event][0]:
            turn[event] = (at, row.get("status", ""))

    groups = defaultdict(list)
    for (run, _), events in turns.items():
        if "input" not in events and "speech" not in events:
            continue
        route = events.get("route", (0, "unknown"))[1]
        kind = events.get("input", (0, "auto"))[1]
        groups[run, route, kind].append(events)
    output = []
    for (run, route, kind), batch in sorted(groups.items()):
        metrics = {}
        for key, (start, end) in PAIRS.items():
            selected = [events for events in batch if start in events]
            if start == "first_end":
                selected = [t for t in selected if t[start][1] == "full"]
            if not selected:
                continue
            deltas = [
                (t[end][0] - t[start][0]) / 1000
                for t in selected
                if end in t and t[end][0] >= t[start][0]
            ]
            metrics[key] = stats(deltas, len(selected))
        statuses = Counter(t.get("output_end", (0, "unreported"))[1] for t in batch)
        starts = Counter(t["first_pcm"][1] for t in batch if "first_pcm" in t)
        output.append({
            "run": run,
            "route": route,
            "input": kind,
            "turns": len(batch),
            "output_status": dict(statuses),
            "first_pcm_dest": dict(starts),
            "ms": metrics,
        })
    return {
        "groups": output,
        "notes": (
            "Desktop audio_segment marks acquisition of the packet that triggers finalization. "
            "audio_last_vad estimates the end of the last accepted VAD frame from the packet clock. "
            "audio_check marks the start of final endpoint inference. audio_endpoint marks the decision. "
            "audio_queued marks publication of the accepted transcript. Waiting for confirmation or an active "
            "turn contributes to final_queue_to_input. Mobile audio_segment marks processing of a complete segment. "
            "First PCM marks a successful sink attempt. "
            "device_first_done is the first completed local output buffer. It excludes reset buffers "
            "and does not measure acoustic onset or phone playback."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    if args.log is None:
        if "WIFE_TIMING_DIR" not in os.environ:
            parser.error("Specify --log or set WIFE_TIMING_DIR")
        args.log = Path(os.environ["WIFE_TIMING_DIR"]) / "turns.jsonl"
    with args.log.open("r", encoding="utf-8-sig") as stream:
        result = summarize((json.loads(line) for line in stream if line.strip()), args.run_id)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
