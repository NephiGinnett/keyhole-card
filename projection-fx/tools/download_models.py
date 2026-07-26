#!/usr/bin/env python3
"""Fetch the MediaPipe .task model files. Run once, needs ~17 MB."""
from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

FILES = {
    "hand_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task",
    # "full" is the middle of the three pose models. "lite" is faster and
    # noticeably sloppier at the wrists; "heavy" is better but roughly doubles
    # tracking cost. Swap the URL here if you want to try them.
    "pose_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/1/pose_landmarker_full.task",
}


def main() -> int:
    MODELS.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        dest = MODELS / name
        if dest.exists() and dest.stat().st_size > 1_000_000:
            print(f"  ok      {name} ({dest.stat().st_size / 1e6:.1f} MB)")
            continue
        print(f"  fetch   {name} ...", flush=True)
        try:
            tmp = dest.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.replace(dest)
            print(f"  done    {name} ({dest.stat().st_size / 1e6:.1f} MB)")
        except Exception as exc:
            print(f"  FAILED  {name}: {exc}", file=sys.stderr)
            print(f"          download manually from {url}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
