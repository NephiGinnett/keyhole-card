"""Shared data model.

Coordinate convention, used everywhere unless a name says otherwise:

    Normalised camera space. x,y in [0,1], origin top-left, y down.
    This is what MediaPipe hands back, and it is resolution independent,
    so changing camera resolution never invalidates a calibration.

The homography in calibrate.py maps this into projector UV space
(also [0,1], origin top-left) right before rendering.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# MediaPipe hand landmark indices worth naming.
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)

# MediaPipe pose landmark indices worth naming.
P_NOSE = 0
P_L_SHOULDER, P_R_SHOULDER = 11, 12
P_L_ELBOW, P_R_ELBOW = 13, 14
P_L_WRIST, P_R_WRIST = 15, 16
P_L_HIP, P_R_HIP = 23, 24
TORSO = (P_L_SHOULDER, P_R_SHOULDER, P_L_HIP, P_R_HIP)


@dataclass
class Hand:
    """21 landmarks, normalised camera space. `points` is (21, 2)."""
    points: np.ndarray
    handedness: str = "Unknown"
    score: float = 1.0

    @property
    def wrist(self) -> np.ndarray:
        return self.points[WRIST]

    @property
    def thumb_tip(self) -> np.ndarray:
        return self.points[THUMB_TIP]

    @property
    def index_tip(self) -> np.ndarray:
        return self.points[INDEX_TIP]

    @property
    def span(self) -> float:
        """Wrist to middle-finger knuckle: the hand's own scale.

        Everything gesture-related is measured in these units rather than in
        frame-normalised distance. A hand two metres from the camera and the
        same hand four metres away produce completely different normalised
        distances for the identical gesture, so any absolute threshold is only
        ever correct at one standing position. Dividing by span makes the
        thresholds hold anywhere in the room.
        """
        return max(float(np.linalg.norm(self.points[9] - self.points[WRIST])), 1e-4)

    @property
    def pinch(self) -> float:
        """Thumb-to-index distance in hand spans. ~0.2 closed, ~1.4 spread."""
        return float(np.linalg.norm(self.thumb_tip - self.index_tip)) / self.span

    @property
    def palm(self) -> np.ndarray:
        return self.points[[WRIST, 5, 9, 13, 17]].mean(axis=0)


@dataclass
class TrackFrame:
    """One instant of tracking. Every field may be empty — the renderer copes."""
    t: float
    hands: list[Hand] = field(default_factory=list)
    pose: np.ndarray | None = None          # (33, 2) normalised, or None
    pose_visibility: np.ndarray | None = None
    mask: np.ndarray | None = None          # (h, w) float32 silhouette in [0,1]
    image: np.ndarray | None = None         # BGR preview frame, or None
    dropped: bool = False                   # True if tracking produced nothing new
