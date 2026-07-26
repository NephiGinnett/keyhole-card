#!/usr/bin/env python3
"""Step 1: does tracking work in your dark room?

No GL, no projector, no effects. Just the camera, the landmarks drawn on top,
and the numbers that tell you whether the room and the lighting are good enough
to build on. Get this solid before touching anything visual — every problem in
this rig is easier to diagnose here than through three layers of shader.

    python tools/tracking_check.py
    python tools/tracking_check.py --camera 2 --no-ir-boost

Keys:  I toggle IR contrast boost   , / . gamma   ; / ' CLAHE strength
       M cycle view (normal / boosted / mask)      S save a still
       R reset the detection-rate counters         ESC quit

What to look for:
  hand rate  > 90%  with a hand in shot
  pose rate  > 90%  with a body in shot
  track ms   < 40   or the effects will feel laggy
  landmarks that sit still when you hold still
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pfx import config as cfgmod
from pfx import debug
from pfx.sources import CameraSource, VideoSource, prepare_for_tracking
from pfx.tracking import Tracker


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-ir-boost", action="store_true")
    ap.add_argument("--seconds", type=float, default=None, help="exit after N seconds")
    args = ap.parse_args()

    cfg = cfgmod.load(args.config)
    if args.camera is not None:
        cfg.camera.index = args.camera
    if args.no_ir_boost:
        cfg.camera.ir_boost = False

    source = VideoSource(args.video, cfg.camera) if args.video else CameraSource(cfg.camera)
    if isinstance(source, CameraSource):
        print(f"camera {cfg.camera.index}: {source.actual_settings()}")
    tracker = Tracker(cfg.camera, cfg.tracking)

    print(__doc__.split("Keys:")[1] if "Keys:" in __doc__ else "")

    view = 0
    views = ("normal", "boosted", "mask")
    hand_hits = deque(maxlen=150)
    pose_hits = deque(maxlen=150)
    ms = deque(maxlen=60)
    t0 = time.monotonic()
    last = t0
    fps = deque(maxlen=30)

    try:
        while True:
            frame = source.read()
            if frame is None:
                break
            now = time.monotonic() - t0

            t = time.perf_counter()
            tf = tracker.process(frame, now)
            ms.append((time.perf_counter() - t) * 1000.0)

            hand_hits.append(1 if tf.hands else 0)
            pose_hits.append(1 if tf.pose is not None else 0)
            n = time.perf_counter()
            fps.append(1.0 / max(n - last, 1e-6))
            last = n

            if views[view] == "boosted":
                shown = cv2.cvtColor(prepare_for_tracking(frame, cfg.camera), cv2.COLOR_RGB2BGR)
            elif views[view] == "mask" and tf.mask is not None:
                m = (np.clip(tf.mask, 0, 1) * 255).astype(np.uint8)
                shown = cv2.applyColorMap(cv2.resize(m, (frame.shape[1], frame.shape[0])),
                                          cv2.COLORMAP_BONE)
            else:
                shown = frame

            tf_shown = tf
            tf_shown.image = shown
            stats = {
                "fps": float(np.mean(fps)) if fps else 0.0,
                "track_fps": float(np.mean(fps)) if fps else 0.0,
                "track_ms": float(np.mean(ms)) if ms else 0.0,
                "hands": len(tf.hands),
                "pose": tf.pose is not None,
                "mask": tf.mask is not None,
                "speed": 0.0,
            }
            canvas = debug.render_overlay(tf_shown, _Empty(), cfg, stats, size=(800, 600))

            hr = 100.0 * (sum(hand_hits) / len(hand_hits)) if hand_hits else 0.0
            pr = 100.0 * (sum(pose_hits) / len(pose_hits)) if pose_hits else 0.0
            info = [
                f"hand rate {hr:5.1f}%    pose rate {pr:5.1f}%",
                f"view [{views[view]}]  ir_boost {'on ' if cfg.camera.ir_boost else 'off'}"
                f"  gamma {cfg.camera.gamma:.2f}  clahe {cfg.camera.clahe_clip:.1f}",
            ]
            y = canvas.shape[0] - 40
            for line in info:
                cv2.putText(canvas, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(canvas, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (120, 255, 150) if hr > 90 else (60, 190, 255), 1, cv2.LINE_AA)
                y += 20

            cv2.imshow("tracking check", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            elif key == ord("i"):
                cfg.camera.ir_boost = not cfg.camera.ir_boost
            elif key == ord("m"):
                view = (view + 1) % len(views)
            elif key == ord(","):
                cfg.camera.gamma = max(0.2, cfg.camera.gamma - 0.05)
            elif key == ord("."):
                cfg.camera.gamma = min(3.0, cfg.camera.gamma + 0.05)
            elif key == ord(";"):
                cfg.camera.clahe_clip = max(0.5, cfg.camera.clahe_clip - 0.5)
            elif key == ord("'"):
                cfg.camera.clahe_clip = min(12.0, cfg.camera.clahe_clip + 0.5)
            elif key == ord("r"):
                hand_hits.clear()
                pose_hits.clear()
            elif key == ord("s"):
                out = Path(__file__).resolve().parent.parent / "captures"
                out.mkdir(exist_ok=True)
                p = out / f"tracking_{time.strftime('%H%M%S')}.png"
                cv2.imwrite(str(p), canvas)
                print(f"wrote {p}")

            if args.seconds and now > args.seconds:
                break
    finally:
        tracker.close()
        source.close()
        cv2.destroyAllWindows()

    print(f"\nfinal: hand {100.0 * sum(hand_hits) / max(len(hand_hits), 1):.1f}%  "
          f"pose {100.0 * sum(pose_hits) / max(len(pose_hits), 1):.1f}%  "
          f"track {np.mean(ms) if ms else 0:.0f} ms")
    print("if these numbers are good, put them in config.toml and move to step 2")
    return 0


class _Empty:
    """Stands in for a SceneState so the shared overlay can be reused here."""
    energy = 0.0
    portals: list = []
    impacts: list = []
    virus_seeds: list = []


if __name__ == "__main__":
    raise SystemExit(main())
