"""A fake performer.

This exists so the whole effects pipeline can be built, tuned and reviewed with
no camera, no projector and no dark room. It emits the same TrackFrames a real
MediaPipe session would, driven by a scripted 24-second routine that hits every
trigger in the rig: portal opens, ring crossing, fast swipes, body contact.

It is also the regression test. `tools/preview.py` renders it headlessly, so a
shader change can be checked frame by frame without hardware.
"""
from __future__ import annotations

import numpy as np

from .types import Hand, TrackFrame

LOOP = 24.0  # seconds


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else np.array([0.0, -1.0], dtype=np.float32)


def make_hand(wrist: np.ndarray, direction: np.ndarray, pinch: float,
              scale: float = 0.16, spread: float = 1.0) -> np.ndarray:
    """21 plausible landmarks from a wrist, a pointing direction and a pinch.

    Not anatomically exact — it only has to be geometrically sane, because what
    the effects consume is fingertips, wrist and palm centre.
    """
    d = _unit(np.asarray(direction, dtype=np.float32))
    p = np.array([-d[1], d[0]], dtype=np.float32)
    wrist = np.asarray(wrist, dtype=np.float32)
    pts = np.zeros((21, 2), dtype=np.float32)
    pts[0] = wrist

    # index, middle, ring, pinky: MCP row across the knuckles, then three joints out
    finger_lat = np.array([-0.28, -0.08, 0.10, 0.27], dtype=np.float32) * spread
    finger_len = np.array([0.62, 0.68, 0.62, 0.50], dtype=np.float32)
    for f, (lat, flen) in enumerate(zip(finger_lat, finger_len)):
        base = wrist + d * (scale * 0.48) + p * (scale * lat)
        fan = d + p * (lat * 0.55)
        fan = _unit(fan)
        for j in range(4):
            pts[5 + f * 4 + j] = base + fan * (scale * flen * (j / 3.0))

    # thumb: swings across the palm as pinch closes
    index_tip = pts[8]
    thumb_base = wrist + d * (scale * 0.18) - p * (scale * 0.34)
    open_tip = wrist + d * (scale * 0.52) - p * (scale * 0.52)
    # pinch 0 = touching the index tip, 1 = fully open
    target = open_tip * pinch + index_tip * (1.0 - pinch)
    for j in range(4):
        pts[1 + j] = thumb_base + (target - thumb_base) * (j / 3.0)
    return pts


def _pose_from_rig(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns (pose33, left_wrist, right_wrist, facing) for the routine."""
    sway = np.sin(t * 0.7) * 0.02
    bob = np.sin(t * 1.4) * 0.012
    cx = 0.5 + sway
    shoulder_y = 0.34 + bob
    hip_y = 0.60 + bob
    sw = 0.085   # half shoulder width
    hw = 0.062

    pose = np.zeros((33, 2), dtype=np.float32)
    pose[0] = [cx, 0.20 + bob]                       # nose
    for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10):        # face cluster, roughly
        pose[i] = [cx + (i % 3 - 1) * 0.015, 0.21 + bob]
    pose[11] = [cx - sw, shoulder_y]
    pose[12] = [cx + sw, shoulder_y]
    pose[23] = [cx - hw, hip_y]
    pose[24] = [cx + hw, hip_y]
    pose[25] = [cx - hw, 0.78 + bob]                 # knees
    pose[26] = [cx + hw, 0.78 + bob]
    pose[27] = [cx - hw, 0.94]                       # ankles
    pose[28] = [cx + hw, 0.94]

    phase = t % LOOP

    # Left arm: works the portal for the first stretch, then rests.
    if phase < 11.0:
        # Held at chest height rather than overhead: the portal grows about its
        # own centre, and a raised hand pushes it off the top of the frame.
        lift = np.clip(phase / 2.5, 0.0, 1.0)
        lw = np.array([cx - 0.22 - 0.05 * np.sin(phase * 0.9),
                       shoulder_y + 0.22 - 0.17 * lift + 0.03 * np.sin(phase * 1.7)], dtype=np.float32)
    else:
        lw = np.array([cx - 0.15, hip_y + 0.02], dtype=np.float32)

    # Right arm: ring reach, then swipes, then a hand-to-chest contact.
    if phase < 6.0:
        rw = np.array([cx + 0.17, shoulder_y + 0.20], dtype=np.float32)
    elif phase < 11.0:
        # reach forward and up through the ring at (0.5, 0.45)
        u = np.clip((phase - 6.0) / 3.0, 0.0, 1.0)
        u = u * u * (3 - 2 * u)
        start = np.array([cx + 0.17, shoulder_y + 0.20], dtype=np.float32)
        end = np.array([0.50, 0.45], dtype=np.float32)
        # overshoot through the ring then pull back, so it crosses twice
        cross = np.sin(np.clip((phase - 6.0) / 5.0, 0, 1) * np.pi * 1.6)
        rw = start + (end - start) * u + np.array([0.0, -0.10], dtype=np.float32) * cross
    elif phase < 16.5:
        # fast horizontal swipes: this is what should trip the crack threshold
        s = (phase - 11.0)
        rw = np.array([cx + 0.30 * np.sin(s * 4.2), shoulder_y - 0.02 + 0.05 * np.cos(s * 2.1)],
                      dtype=np.float32)
    else:
        # move the hand onto the sternum and hold: seeds the virus
        u = np.clip((phase - 16.5) / 2.0, 0.0, 1.0)
        u = u * u * (3 - 2 * u)
        start = np.array([cx + 0.30, shoulder_y], dtype=np.float32)
        end = np.array([cx + 0.01, (shoulder_y + hip_y) * 0.5], dtype=np.float32)
        rw = start + (end - start) * u

    pose[15] = lw
    pose[16] = rw
    pose[13] = (pose[11] + lw) * 0.5 + np.array([-0.04, 0.0], dtype=np.float32)
    pose[14] = (pose[12] + rw) * 0.5 + np.array([0.04, 0.0], dtype=np.float32)
    for i in (17, 19, 21):
        pose[i] = lw
    for i in (18, 20, 22):
        pose[i] = rw
    return pose, lw, rw, np.array([cx, shoulder_y], dtype=np.float32)


def _silhouette(pose: np.ndarray, w: int = 320, h: int = 240) -> np.ndarray:
    """Rasterise a body mask, standing in for Kinect depth or MediaPipe segmentation."""
    import cv2
    m = np.zeros((h, w), dtype=np.uint8)
    px = lambda p: (int(p[0] * w), int(p[1] * h))

    torso = np.array([px(pose[11]), px(pose[12]), px(pose[24]), px(pose[23])], dtype=np.int32)
    cv2.fillConvexPoly(m, torso, 255)
    cv2.circle(m, px(pose[0]), int(0.045 * h * 1.4), 255, -1)
    limbs = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]
    for a, b in limbs:
        cv2.line(m, px(pose[a]), px(pose[b]), 255, int(0.030 * h))
    m = cv2.GaussianBlur(m, (0, 0), 3.0)
    return (m.astype(np.float32) / 255.0)


class SyntheticStream:
    """Drop-in replacement for TrackStream, with no camera behind it."""

    def __init__(self, make_mask: bool = True, speed: float = 1.0):
        self.make_mask = make_mask
        self.speed = speed
        self.frames = 0
        self.track_ms = 0.0
        self.error = None
        self._t = 0.0

    def start(self) -> "SyntheticStream":
        return self

    def frame_at(self, t: float) -> TrackFrame:
        t = t * self.speed
        pose, lw, rw, chest = _pose_from_rig(t)
        phase = t % LOOP

        # Left hand opens and closes the between-fingers portal.
        pinch_l = 0.5 - 0.5 * np.cos(np.clip((phase - 1.0) / 1.4, 0, None) * 2.0)
        pinch_l = float(np.clip(pinch_l, 0.0, 1.0)) if phase < 11.0 else 0.05
        left = make_hand(lw, np.array([-0.25, -1.0]), pinch_l, scale=0.15)

        pinch_r = 0.15 if phase < 16.5 else 0.1
        rdir = (chest - rw) if phase >= 16.5 else np.array([0.25, -1.0], dtype=np.float32)
        right = make_hand(rw, rdir, pinch_r, scale=0.15)

        tf = TrackFrame(
            t=t,
            hands=[Hand(left, "Left", 1.0), Hand(right, "Right", 1.0)],
            pose=pose,
            pose_visibility=np.ones(33, dtype=np.float32),
            mask=_silhouette(pose) if self.make_mask else None,
        )
        self.frames += 1
        return tf

    def read(self) -> TrackFrame:
        import time
        return self.frame_at(time.monotonic() % 1e6)

    def stop(self) -> None:
        pass
