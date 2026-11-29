#!/usr/bin/env python3
"""
Rewrite the frame timestamps of eval fixtures from their videos' PTS.

    python python/retime_fixture.py                 # every fixture with a video in eval/videos
    python python/retime_fixture.py pol_ita_r1 ...  # just these clips
    python python/retime_fixture.py --check         # report the largest change, write nothing

The analyzer used to time frames as frame_index / fps, which is wrong on
variable-frame-rate (phone) video. It now reads each frame's PTS
(analyzer.FrameClock). This brings fixtures exported before that change in
line without running the analyzer again: only "timestamp" fields change.
"""

import argparse
import json
import os
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyzer import FrameClock  # noqa: E402

EVAL_DIR = os.path.join(HERE, os.pardir, "eval")


def video_times(path: str) -> list[float]:
    """Each frame's time (s from the first frame), in decode order, from its PTS."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    clock = FrameClock(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    times = []
    while cap.grab():
        times.append(clock.time(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0))
    cap.release()
    return times


def retime(clip: str, check: bool) -> None:
    fx_path = os.path.join(EVAL_DIR, "fixtures", f"{clip}.json")
    video = os.path.join(EVAL_DIR, "videos", f"{clip}.mp4")
    if not os.path.isfile(video):
        print(f"{clip}: no video in eval/videos, skipped")
        return
    with open(fx_path, encoding="utf8") as f:
        fx = json.load(f)
    times = video_times(video)
    frames = fx["frames"]
    if len(times) < len(frames):
        print(f"{clip}: video has {len(times)} frames, fixture {len(frames)}: skipped")
        return
    worst = 0.0
    for fr in frames:
        t = times[fr["frame"]]
        worst = max(worst, abs(t - fr["timestamp"]))
        fr["timestamp"] = t
    print(f"{clip}: {len(frames)} frames, largest change {worst * 1000:.1f} ms")
    if not check:
        with open(fx_path, "w", encoding="utf8") as f:
            json.dump(fx, f, separators=(",", ":"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    clips = args.clips or sorted(n[:-5] for n in os.listdir(os.path.join(EVAL_DIR, "fixtures")) if n.endswith(".json"))
    for clip in clips:
        retime(clip, args.check)


if __name__ == "__main__":
    main()
