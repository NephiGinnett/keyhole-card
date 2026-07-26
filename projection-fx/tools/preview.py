#!/usr/bin/env python3
"""Render the synthetic performance headlessly.

No camera, no projector, no display. This is how the look gets reviewed and how
shader changes get checked. Writes PNG stills, a contact sheet, or an MP4.

    python tools/preview.py --sheet                    # 12-up contact sheet
    python tools/preview.py --video out.mp4 --seconds 24
    python tools/preview.py --at 13.5 --out frame.png  # one exact moment

On a machine with no GPU it falls back to Mesa's software renderer, which is
slow but pixel-correct.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import moderngl

from pfx import config as cfgmod
from pfx.renderer import Renderer
from pfx.signals import SignalEngine
from pfx.synthetic import LOOP, SyntheticStream


def make_context() -> moderngl.Context:
    for backend in ("egl", None):
        try:
            return moderngl.create_context(standalone=True, backend=backend) if backend \
                else moderngl.create_context(standalone=True)
        except Exception:
            continue
    raise RuntimeError(
        "could not create a headless GL context.\n"
        "On Linux install libegl1 and libgl1. On macOS and Windows, run "
        "`python run.py --synthetic` instead — a real window always works."
    )


def build(width: int, height: int, config_path: str | None):
    cfg = cfgmod.load(config_path)
    cfg.display.width, cfg.display.height = width, height
    ctx = make_context()
    renderer = Renderer(ctx, cfg, (width, height))
    engine = SignalEngine(cfg)
    stream = SyntheticStream()
    return cfg, ctx, renderer, engine, stream


def run_to(renderer: Renderer, engine: SignalEngine, stream: SyntheticStream,
           t_end: float, fps: float, on_frame=None) -> None:
    """Step the simulation from 0 to t_end. Feedback effects need real history,
    so a single frame at t=13.5 cannot just be evaluated in isolation."""
    dt = 1.0 / fps
    n = max(1, int(round(t_end * fps)))
    for i in range(n):
        t = i * dt
        tf = stream.frame_at(t)
        st = engine.update(tf, t)
        renderer.render(st, dt=dt)
        if on_frame is not None:
            on_frame(i, t, renderer)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--seconds", type=float, default=LOOP)
    ap.add_argument("--at", type=float, default=None, help="render one moment, in seconds")
    ap.add_argument("--out", default=None)
    ap.add_argument("--sheet", action="store_true", help="12-up contact sheet across the routine")
    ap.add_argument("--video", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    outdir = Path(__file__).resolve().parent.parent / "captures"
    outdir.mkdir(exist_ok=True)

    cfg, ctx, renderer, engine, stream = build(args.width, args.height, args.config)
    print(f"GL: {ctx.info['GL_RENDERER']} ({ctx.info['GL_VERSION']})")

    t0 = time.perf_counter()

    if args.at is not None:
        run_to(renderer, engine, stream, args.at, args.fps)
        out = Path(args.out) if args.out else outdir / f"frame_{args.at:.2f}.png"
        cv2.imwrite(str(out), cv2.cvtColor(renderer.read_rgb(), cv2.COLOR_RGB2BGR))
        print(f"wrote {out}")

    elif args.sheet:
        times = np.linspace(1.0, LOOP - 0.5, 12)
        tiles: list[np.ndarray] = []
        captured: dict[int, np.ndarray] = {}
        want = {int(round(t * args.fps)): t for t in times}

        def grab(i, t, r):
            if i in want:
                img = r.read_rgb()
                label = f"{t:5.1f}s"
                cv2.putText(img, label, (10, img.shape[0] - 12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 200, 255), 1, cv2.LINE_AA)
                captured[i] = img

        run_to(renderer, engine, stream, LOOP, args.fps, on_frame=grab)
        for i in sorted(captured):
            tiles.append(captured[i])
        rows = [np.hstack(tiles[r * 4:(r + 1) * 4]) for r in range(len(tiles) // 4)]
        sheet = np.vstack(rows)
        out = Path(args.out) if args.out else outdir / "contact_sheet.png"
        cv2.imwrite(str(out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        print(f"wrote {out}  ({sheet.shape[1]}x{sheet.shape[0]})")

    elif args.video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(args.video, fourcc, args.fps, (args.width, args.height))

        def write(i, t, r):
            vw.write(cv2.cvtColor(r.read_rgb(), cv2.COLOR_RGB2BGR))

        run_to(renderer, engine, stream, args.seconds, args.fps, on_frame=write)
        vw.release()
        print(f"wrote {args.video}")

    else:
        run_to(renderer, engine, stream, args.seconds, args.fps)
        out = Path(args.out) if args.out else outdir / "last.png"
        cv2.imwrite(str(out), cv2.cvtColor(renderer.read_rgb(), cv2.COLOR_RGB2BGR))
        print(f"wrote {out}")

    frames = max(1, int(args.seconds * args.fps))
    dt = time.perf_counter() - t0
    print(f"{dt:.1f}s wall, {frames / dt:.1f} frames/s at {args.width}x{args.height}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
