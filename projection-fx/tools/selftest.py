#!/usr/bin/env python3
"""Headless regression test. No camera, no projector, no display.

Runs the synthetic performer through the whole pipeline and asserts that each
effect actually fires and actually puts light on the screen. Catches the class
of bug where a shader still compiles and the app still runs, but an effect
quietly stopped triggering.

    python tools/selftest.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pfx import config as cfgmod
from pfx.calibrate import TARGETS, residuals, solve_homography
from pfx.filters import OneEuro
from pfx.renderer import Renderer
from pfx.signals import SignalEngine
from pfx.synthetic import LOOP, SyntheticStream

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}{'  ' + detail if detail else ''}")
    if not ok:
        FAILURES.append(name)


def test_filter() -> None:
    print("\none euro filter")
    f = OneEuro(min_cutoff=1.0, beta=0.0)
    rng = np.random.default_rng(1)
    truth = np.zeros((2,), dtype=np.float32)
    errs_raw, errs_filt = [], []
    for i in range(200):
        t = i / 60.0
        noisy = truth + rng.normal(0, 0.01, 2).astype(np.float32)
        out = f(noisy, t)
        if i > 50:
            errs_raw.append(np.linalg.norm(noisy - truth))
            errs_filt.append(np.linalg.norm(out - truth))
    check("smooths a still signal", np.mean(errs_filt) < np.mean(errs_raw) * 0.6,
          f"noise {np.mean(errs_raw):.4f} -> {np.mean(errs_filt):.4f}")

    f2 = OneEuro(min_cutoff=1.0, beta=0.5)
    last = None
    for i in range(120):
        t = i / 60.0
        last = f2(np.array([t * 2.0, 0.0], dtype=np.float32), t)
    check("tracks a ramp without runaway lag", abs(last[0] - 2.0 * (119 / 60.0)) < 0.15,
          f"lag {abs(last[0] - 2.0 * (119 / 60.0)):.3f}")


def test_homography() -> None:
    print("\nhomography")
    H_true = np.array([[0.92, 0.05, 0.02], [-0.03, 1.08, -0.05], [0.06, -0.04, 1.0]])
    hom = np.hstack([TARGETS, np.ones((4, 1))]) @ H_true.T
    dst = hom[:, :2] / hom[:, 2:3]
    H = solve_homography(TARGETS, dst)
    check("recovers a known transform", residuals(H, TARGETS, dst).max() < 1e-9)
    ident = solve_homography(TARGETS, TARGETS)
    check("identity when points match", np.allclose(ident, np.eye(3), atol=1e-9))


def test_pipeline() -> None:
    print("\nfull pipeline over the synthetic routine")
    import moderngl

    try:
        ctx = moderngl.create_context(standalone=True, backend="egl")
    except Exception:
        try:
            ctx = moderngl.create_context(standalone=True)
        except Exception as exc:
            check("headless GL context", False, str(exc))
            return

    cfg = cfgmod.load()
    w, h = 480, 270
    cfg.display.width, cfg.display.height = w, h
    renderer = Renderer(ctx, cfg, (w, h))
    engine = SignalEngine(cfg)
    stream = SyntheticStream()

    fps = 30.0
    seen = {"portal": 0, "crack": 0, "burst": 0, "seed": 0}
    peak = {"portal": 0.0, "crack": 0.0, "virus": 0.0, "particles": 0.0, "out": 0.0}
    black_frames = 0
    n = int(LOOP * fps)

    for i in range(n):
        t = i / fps
        st = engine.update(stream.frame_at(t), t)
        renderer.render(st, dt=1.0 / fps)

        seen["portal"] += len(st.portals) > 0
        seen["crack"] += len(st.impacts) > 0
        seen["burst"] += len(st.ring_bursts) > 0
        seen["seed"] += len(st.virus_seeds) > 0

        if i % 5 == 0:
            peak["portal"] = max(peak["portal"], _peak(renderer.portal_tex, 4))
            peak["crack"] = max(peak["crack"], _peak(renderer.crack_tex[renderer._crack_i], 1))
            peak["virus"] = max(peak["virus"], _peak(renderer.virus_tex[renderer._virus_i], 2, ch=1))
            peak["particles"] = max(peak["particles"], _peak(renderer.parts_tex, 4))
            rgb = renderer.read_rgb()
            peak["out"] = max(peak["out"], float(rgb.max()) / 255.0)
            if rgb.max() < 2:
                black_frames += 1

    check("portal opens", seen["portal"] > 30, f"{seen['portal']} frames")
    check("portal draws light", peak["portal"] > 0.05, f"peak {peak['portal']:.2f}")
    check("swipe triggers cracks", seen["crack"] > 10, f"{seen['crack']} frames")
    check("crack draws light", peak["crack"] > 0.05, f"peak {peak['crack']:.2f}")
    check("arm crossing spawns a burst", seen["burst"] > 0, f"{seen['burst']} events")
    check("burst draws particles", peak["particles"] > 0.02, f"peak {peak['particles']:.2f}")
    check("body contact seeds the virus", seen["seed"] > 5, f"{seen['seed']} frames")
    check("virus grows", peak["virus"] > 0.10, f"peak B {peak['virus']:.2f}")
    check("composite is not black", peak["out"] > 0.20, f"peak {peak['out']:.2f}")
    check("no all-black stretches", black_frames < 3, f"{black_frames} black samples")

    # Feedback state must actually clear, or R does nothing during a shoot.
    renderer.reset()
    check("reset clears cracks", _peak(renderer.crack_tex[renderer._crack_i], 1) < 1e-3)
    check("reset clears infection", _peak(renderer.virus_tex[renderer._virus_i], 2, ch=1) < 1e-3)


def _peak(tex, components: int, ch: int | None = None) -> float:
    dtype = np.float16 if tex.dtype == "f2" else np.float32
    a = np.frombuffer(tex.read(), dtype=dtype).reshape(tex.height, tex.width, components)
    a = a.astype(np.float32)
    return float(a[:, :, ch].max() if ch is not None else a.max())


def test_scale_invariance() -> None:
    """The same gesture at two distances must produce the same trigger."""
    print("\nscale invariance")
    from pfx.synthetic import make_hand
    from pfx.types import Hand

    pinches = []
    for scale in (0.30, 0.15, 0.075):        # performer stepping away from the lens
        pts = make_hand(np.array([0.5, 0.5]), np.array([0.0, -1.0]), 0.9, scale=scale)
        pinches.append(Hand(pts).pinch)
    spread = max(pinches) - min(pinches)
    check("pinch reads the same at 3 distances", spread < 0.05,
          f"values {[round(p, 3) for p in pinches]}")


def main() -> int:
    print("projection-fx self test")
    test_filter()
    test_homography()
    test_scale_invariance()
    test_pipeline()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
