"""Camera-to-projector alignment.

The brief calls this out as the thing that ruins body projection, and it is
right. Camera and projector never share an optical axis exactly, so a hand the
camera sees at one place is not where the projector paints. Without correcting
for it the effects sit next to the performer instead of on them, and the error
grows as they move across the space.

A homography (plane-to-plane mapping) fixes this exactly when the action happens
roughly in one plane — a performer moving across a stage at a fairly constant
distance from the lens. It cannot fix parallax from someone walking a long way
toward or away from the camera; for that you need depth, which is the strongest
practical argument for the Kinect option in the brief.

Procedure: project four known points, stand so a fingertip lands on each in
turn, record where the camera sees that fingertip, solve for H.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CALIB_PATH = ROOT / "calibration.json"

# Where the four targets are drawn in projector UV. Inset from the corners so
# they stay inside both the projected image and the camera's field of view.
TARGETS = np.array([
    [0.20, 0.20],
    [0.80, 0.20],
    [0.80, 0.80],
    [0.20, 0.80],
], dtype=np.float64)


def solve_homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares homography mapping src -> dst. Both (N,2), N >= 4.

    Uses the standard DLT: each correspondence contributes two rows to a linear
    system whose null vector is the flattened matrix.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need at least 4 matched points")

    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    A = np.array(rows, dtype=np.float64)
    _, _, vt = np.linalg.svd(A)
    H = vt[-1].reshape(3, 3)
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def residuals(H: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Per-point reprojection error, in normalised units."""
    src = np.atleast_2d(np.asarray(src, dtype=np.float64))
    hom = np.hstack([src, np.ones((len(src), 1))])
    out = hom @ H.T
    out = out[:, :2] / out[:, 2:3]
    return np.linalg.norm(out - np.asarray(dst, dtype=np.float64), axis=1)


def save(H: np.ndarray, meta: dict | None = None, path: Path | None = None) -> Path:
    path = path or CALIB_PATH
    payload = {"homography": np.asarray(H, dtype=float).tolist(), "meta": meta or {}}
    path.write_text(json.dumps(payload, indent=2))
    return path


def load(path: Path | None = None) -> np.ndarray | None:
    path = path or CALIB_PATH
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
        H = np.array(data["homography"], dtype=np.float64)
        return H if H.shape == (3, 3) else None
    except Exception:
        return None
