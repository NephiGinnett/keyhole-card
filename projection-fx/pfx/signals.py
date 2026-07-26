"""Tracking data -> effect parameters.

Everything the shaders need is derived here: portal geometry, swipe impacts,
ring crossings, virus seed points and a global motion energy. Keeping this in
one place means the shaders stay dumb and the interaction design is readable
and tweakable without touching GLSL.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Config
from .types import FINGERTIPS, TrackFrame, P_L_SHOULDER, P_R_SHOULDER, P_L_HIP, P_R_HIP


@dataclass
class Impact:
    pos: np.ndarray          # projector UV
    t0: float
    seed: float
    strength: float


@dataclass
class SceneState:
    t: float = 0.0
    dt: float = 0.0
    portals: list[tuple[np.ndarray, np.ndarray, float]] = field(default_factory=list)
    impacts: list[Impact] = field(default_factory=list)
    ring_bursts: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list)  # pos, dir
    virus_seeds: list[np.ndarray] = field(default_factory=list)   # camera space
    energy: float = 0.0
    mask: np.ndarray | None = None
    has_pose: bool = False
    hand_count: int = 0


def _seg_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-9:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(((p - a) @ ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + ab * t)))


def _point_in_quad(p: np.ndarray, quad: np.ndarray) -> bool:
    sign = 0
    for i in range(4):
        a, b = quad[i], quad[(i + 1) % 4]
        cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        s = 1 if cross > 0 else -1
        if sign == 0:
            sign = s
        elif s != sign:
            return False
    return True


class SignalEngine:
    def __init__(self, cfg: Config, homography: np.ndarray | None = None):
        self.cfg = cfg
        self.H = np.eye(3, dtype=np.float32) if homography is None else homography.astype(np.float32)
        self.state = SceneState()
        self._prev_frame_t: float | None = None
        self._prev_pts: dict[str, np.ndarray] = {}
        self._last_crack_t = -1e9
        self._last_burst_t = -1e9
        self._ring_inside: dict[str, bool] = {}
        self._energy = 0.0
        self._virus_hold = 0.0
        self.last_speed = 0.0     # fastest tracked point, hand spans/sec

    def set_homography(self, H: np.ndarray) -> None:
        self.H = H.astype(np.float32)

    def warp(self, pts: np.ndarray) -> np.ndarray:
        """Camera-normalised -> projector UV."""
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float32))
        hom = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float32)])
        out = hom @ self.H.T
        w = np.where(np.abs(out[:, 2:3]) < 1e-8, 1e-8, out[:, 2:3])
        return (out[:, :2] / w).astype(np.float32)

    def update(self, tf: TrackFrame | None, now: float) -> SceneState:
        st = self.state
        st.dt = max(now - st.t, 0.0) if st.t else 0.0
        st.t = now
        # Stop redrawing an impact once it has finished growing. The crack is
        # already baked into the feedback buffer at that point, and leaving it
        # in the uniform list would keep re-stamping it at full brightness,
        # which defeats the decay entirely.
        st.impacts = [im for im in st.impacts if now - im.t0 < 2.0]
        st.ring_bursts = []
        st.virus_seeds = []

        if tf is None:
            self._energy *= 0.90
            st.energy = self._energy
            return st

        st.mask = tf.mask
        st.has_pose = tf.pose is not None
        st.hand_count = len(tf.hands)

        # Only recompute motion when tracking actually advanced. The render loop
        # runs faster than tracking, and dividing by a near-zero dt would make
        # velocities explode and trigger phantom cracks.
        new_data = self._prev_frame_t is None or tf.t > self._prev_frame_t + 1e-6
        dt = (tf.t - self._prev_frame_t) if (self._prev_frame_t is not None) else 0.0
        if new_data:
            self._prev_frame_t = tf.t

        self._portals(tf, st)
        if new_data and dt > 1e-4:
            self._motion(tf, st, dt, now)
        self._virus(tf, st, now)

        st.energy = self._energy
        return st

    # -- effect 1 -----------------------------------------------------------
    def _portals(self, tf: TrackFrame, st: SceneState) -> None:
        c = self.cfg.portal
        st.portals = []
        if not c.enabled:
            return
        for hand in tf.hands:
            pinch = hand.pinch
            # Opens as the fingers separate: a tear pulled open, not a pinch.
            strength = float(np.clip((pinch - c.open_min) / max(c.open_max - c.open_min, 1e-4), 0.0, 1.0))
            if strength <= 0.01:
                continue
            a, b = self.warp(np.stack([hand.thumb_tip, hand.index_tip]))
            st.portals.append((a, b, strength * c.gain))

    # -- effects 2 and 3 ----------------------------------------------------
    def _motion(self, tf: TrackFrame, st: SceneState, dt: float, now: float) -> None:
        crack = self.cfg.crack
        ring = self.cfg.ring
        speeds: list[float] = []

        for i, hand in enumerate(tf.hands):
            key = f"{hand.handedness}{i}"
            cur = hand.points[[0, *FINGERTIPS]].copy()
            prev = self._prev_pts.get(key)
            self._prev_pts[key] = cur
            if prev is None or prev.shape != cur.shape:
                continue

            # Speed in hand spans per second, so the threshold does not change
            # meaning when the performer steps toward or away from the camera.
            vel = (cur - prev) / (dt * hand.span)
            speed = float(np.linalg.norm(vel, axis=1).max())
            speeds.append(speed)

            # Screen crack: a fast swipe past threshold, rate limited so one
            # gesture makes one crack rather than a smear of thirty.
            if (crack.enabled and speed > crack.speed_trigger
                    and now - self._last_crack_t > crack.cooldown):
                fastest = int(np.argmax(np.linalg.norm(vel, axis=1)))
                pos = self.warp(cur[fastest])[0]
                over = (speed - crack.speed_trigger) / max(crack.speed_trigger, 1e-3)
                st.impacts.append(Impact(
                    pos=pos, t0=now,
                    seed=float((now * 977.0) % 1000.0),
                    strength=float(np.clip(0.5 + over, 0.5, 2.0)) * crack.gain,
                ))
                if len(st.impacts) > crack.max_impacts:
                    st.impacts.pop(0)
                self._last_crack_t = now

            # Arm through the portal ring.
            if ring.enabled:
                w = self.warp(hand.points[0])[0]
                center = np.array([ring.center_x, ring.center_y], dtype=np.float32)
                inside = float(np.linalg.norm(w - center)) < ring.radius
                was = self._ring_inside.get(key, inside)
                self._ring_inside[key] = inside
                if inside != was and now - self._last_burst_t > ring.burst_cooldown:
                    d = w - center
                    n = float(np.linalg.norm(d))
                    direction = d / n if n > 1e-6 else np.array([0.0, -1.0], dtype=np.float32)
                    hit = center + direction * ring.radius
                    st.ring_bursts.append((hit, direction if inside else -direction))
                    self._last_burst_t = now

        live = {f"{h.handedness}{i}" for i, h in enumerate(tf.hands)}
        for k in list(self._prev_pts):
            if k not in live:
                self._prev_pts.pop(k, None)
                self._ring_inside.pop(k, None)

        self.last_speed = max(speeds, default=0.0)
        target = float(np.clip(self.last_speed / 14.0, 0.0, 1.0)) * self.cfg.glitch.energy_gain
        # Asymmetric smoothing: snap up on a hit, ease down after.
        rate = 0.55 if target > self._energy else 0.06
        self._energy += (target - self._energy) * rate

    # -- effect 4 -----------------------------------------------------------
    def _virus(self, tf: TrackFrame, st: SceneState, now: float) -> None:
        c = self.cfg.virus
        if not c.enabled or tf.pose is None:
            return
        pose = tf.pose
        quad = np.stack([pose[P_L_SHOULDER], pose[P_R_SHOULDER], pose[P_R_HIP], pose[P_L_HIP]])

        contacts: list[np.ndarray] = []
        for hand in tf.hands:
            reach = c.contact_distance * hand.span
            for tip in hand.points[list(FINGERTIPS)]:
                near = _point_in_quad(tip, quad) or min(
                    _seg_distance(tip, quad[i], quad[(i + 1) % 4]) for i in range(4)
                ) < reach
                if not near:
                    continue
                # The infection has to start on the body. Without this check a
                # fingertip hovering just off the silhouette seeds the sim in
                # empty space, where the mask then immediately kills it — which
                # looks like the effect randomly failing.
                if tf.mask is not None and not self._on_body(tf.mask, tip):
                    continue
                contacts.append(tip)
                break

        # Hold before seeding, then keep seeding while the touch is maintained,
        # so it reads as infection taking hold rather than a one-frame flash.
        if contacts:
            self._virus_hold += st.dt
            if self._virus_hold >= c.contact_dwell:
                st.virus_seeds = contacts[:4]
        else:
            self._virus_hold = 0.0

    @staticmethod
    def _on_body(mask: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> bool:
        h, w = mask.shape[:2]
        x = int(np.clip(p[0] * w, 0, w - 1))
        y = int(np.clip(p[1] * h, 0, h - 1))
        return bool(mask[y, x] >= threshold)
