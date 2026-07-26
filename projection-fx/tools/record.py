#!/usr/bin/env python3
"""Record raw camera footage to a file.

The single best use of a night with the rig set up. Shoot a few minutes of the
movement you actually want — the swipes, the reach, the hand landing on the
chest — and every subsequent tuning session can run against that file instead
of needing the dark room, the projector and a second person.

    python tools/record.py takes/portal.mp4 --seconds 120
    python run.py --video takes/portal.mp4        # tune against it later

Records the untouched camera image, not the boosted one, so IR contrast
settings stay adjustable afterwards.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pfx import config as cfgmod
from pfx.sources import CameraSource


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("output")
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    if args.camera is not None:
        cfg.camera.index = args.camera
    # Recording the mirrored image would bake the flip in; keep the raw feed.
    cfg.camera.flip_horizontal = False

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    source = CameraSource(cfg.camera)
    got = source.actual_settings()
    fps = got["fps"] if got["fps"] and got["fps"] > 1 else cfg.camera.fps
    print(f"camera {cfg.camera.index}: {got}")

    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                             (got["width"], got["height"]))
    if not writer.isOpened():
        print("could not open the output file for writing", file=sys.stderr)
        return 1

    print(f"recording {args.seconds:.0f}s to {out}   (ESC or q to stop early)")
    t0 = time.monotonic()
    frames = 0
    try:
        while time.monotonic() - t0 < args.seconds:
            frame = source.read()
            if frame is None:
                break
            writer.write(frame)
            frames += 1

            if not args.no_preview:
                shown = frame.copy()
                left = args.seconds - (time.monotonic() - t0)
                cv2.putText(shown, f"REC {left:5.1f}s  {frames} frames", (10, 26),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 255), 2, cv2.LINE_AA)
                cv2.imshow("recording", shown)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
    finally:
        writer.release()
        source.close()
        cv2.destroyAllWindows()

    dur = time.monotonic() - t0
    print(f"wrote {out}  ({frames} frames, {dur:.1f}s, {frames / max(dur, 1e-3):.1f} fps)")
    print(f"next: python run.py --video {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
