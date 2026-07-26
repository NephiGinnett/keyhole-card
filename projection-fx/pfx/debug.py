"""Diagnostic overlay, drawn with OpenCV on the operator's screen.

Deliberately kept out of the GL pipeline: the projector output must stay pure
black-plus-effects, so every number, skeleton and readout lives in a second
window on the laptop. In a dark room this is the window you actually watch.
"""
from __future__ import annotations

import cv2
import numpy as np

from .types import TORSO, TrackFrame

HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

POSE_EDGES = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (23, 25), (25, 27), (24, 26), (26, 28),
]

CYAN = (255, 220, 90)
GREEN = (120, 255, 150)
AMBER = (60, 190, 255)
RED = (90, 90, 255)
GREY = (140, 140, 140)


def render_overlay(tf: TrackFrame | None, state, cfg, stats: dict,
                   size: tuple[int, int] = (640, 480)) -> np.ndarray:
    w, h = size
    if tf is not None and tf.image is not None:
        canvas = cv2.resize(tf.image, (w, h)).copy()
        canvas = (canvas * 0.45).astype(np.uint8)
    else:
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

    if tf is not None and tf.mask is not None:
        m = cv2.resize(tf.mask, (w, h))
        edge = (np.abs(cv2.Laplacian(m, cv2.CV_32F, ksize=3)) > 0.06).astype(np.uint8)
        canvas[edge > 0] = (70, 70, 70)

    px = lambda p: (int(p[0] * w), int(p[1] * h))

    if tf is not None and tf.pose is not None:
        for a, b in POSE_EDGES:
            cv2.line(canvas, px(tf.pose[a]), px(tf.pose[b]), GREY, 1, cv2.LINE_AA)
        quad = np.array([px(tf.pose[i]) for i in TORSO], dtype=np.int32)
        quad = quad[[0, 1, 3, 2]]        # shoulders then hips, wound correctly
        cv2.polylines(canvas, [quad], True, AMBER, 1, cv2.LINE_AA)

    if tf is not None:
        for hand in tf.hands:
            for a, b in HAND_EDGES:
                cv2.line(canvas, px(hand.points[a]), px(hand.points[b]), CYAN, 1, cv2.LINE_AA)
            for p in hand.points:
                cv2.circle(canvas, px(p), 2, CYAN, -1, cv2.LINE_AA)
            cv2.line(canvas, px(hand.thumb_tip), px(hand.index_tip), GREEN, 1, cv2.LINE_AA)
            mid = (hand.thumb_tip + hand.index_tip) * 0.5
            cv2.putText(canvas, f"{hand.pinch:.2f}", px(mid + np.array([0.01, -0.01])),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREEN, 1, cv2.LINE_AA)

    lines = [
        f"render {stats.get('fps', 0):5.1f} fps   track {stats.get('track_fps', 0):4.1f} fps "
        f"({stats.get('track_ms', 0):.0f} ms)",
        f"hands {stats.get('hands', 0)}   pose {'yes' if stats.get('pose') else 'no '}   "
        f"mask {'yes' if stats.get('mask') else 'no '}",
        f"speed {stats.get('speed', 0):5.1f} / {cfg.crack.speed_trigger:.1f} spans/s   "
        f"energy {getattr(state, 'energy', 0.0):.2f}",
        f"portals {len(getattr(state, 'portals', []))}   cracks {len(getattr(state, 'impacts', []))}"
        f"   seeds {len(getattr(state, 'virus_seeds', []))}",
    ]
    flags = []
    for name, on in (("portal", cfg.portal.enabled), ("ring", cfg.ring.enabled),
                     ("crack", cfg.crack.enabled), ("virus", cfg.virus.enabled),
                     ("glitch", cfg.glitch.enabled), ("gate", cfg.display.body_gate)):
        flags.append(name if on else name.upper()[0].lower() + "-")
    lines.append("  ".join(f"[{f}]" for f in flags))

    y = 18
    for i, line in enumerate(lines):
        cv2.putText(canvas, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    GREEN if i < 4 else AMBER, 1, cv2.LINE_AA)
        y += 17

    if stats.get("warning"):
        cv2.putText(canvas, stats["warning"], (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, RED, 2, cv2.LINE_AA)

    return canvas


def help_text() -> str:
    return (
        "keys:  1 portal   2 ring   3 crack   4 virus   G body-gate   B glitch\n"
        "       R reset feedback   [ / ] crack threshold   - / = portal size\n"
        "       F fullscreen   TAB next monitor   S screenshot   C calibrate   ESC quit"
    )
