"""MediaPipe tracking.

Note on the API: MediaPipe 0.10.35 removed the old `mp.solutions.hands` /
`mp.solutions.pose` modules entirely. Almost every tutorial you will find
online still uses them and will fail with `AttributeError: module 'mediapipe'
has no attribute 'solutions'`. This file uses the current Tasks API, which
needs the `.task` model files on disk — run `python tools/download_models.py`.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np

from .config import CameraCfg, TrackingCfg
from .filters import OneEuro
from .sources import FrameSource, prepare_for_tracking
from .types import TrackFrame, Hand

MODELS = Path(__file__).resolve().parent.parent / "models"
HAND_MODEL = MODELS / "hand_landmarker.task"
POSE_MODEL = MODELS / "pose_landmarker.task"


class Tracker:
    """Turns BGR frames into TrackFrames. Not thread safe — one per thread."""

    def __init__(self, cam: CameraCfg, cfg: TrackingCfg):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.cam = cam
        self.cfg = cfg
        self._hand_filters: dict[str, OneEuro] = {}
        self._pose_filter = OneEuro(cfg.smooth_min_cutoff, cfg.smooth_beta)
        self._last_ts_ms = -1

        missing = [p for p in (HAND_MODEL, POSE_MODEL) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "missing model files: " + ", ".join(p.name for p in missing)
                + "\nRun: python tools/download_models.py"
            )

        self.hands = None
        self.pose = None
        if cfg.hands:
            self.hands = vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=cfg.max_hands,
                    min_hand_detection_confidence=cfg.hand_confidence,
                    min_tracking_confidence=cfg.hand_confidence,
                )
            )
        if cfg.pose:
            self.pose = vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
                    running_mode=vision.RunningMode.VIDEO,
                    min_pose_detection_confidence=cfg.pose_confidence,
                    min_tracking_confidence=cfg.pose_confidence,
                    output_segmentation_masks=cfg.segmentation,
                )
            )

    def _smooth_hand(self, key: str, pts: np.ndarray, t: float) -> np.ndarray:
        f = self._hand_filters.get(key)
        if f is None:
            f = OneEuro(self.cfg.smooth_min_cutoff, self.cfg.smooth_beta)
            self._hand_filters[key] = f
        return f(pts, t)

    def process(self, frame_bgr: np.ndarray, t: float) -> TrackFrame:
        rgb = prepare_for_tracking(frame_bgr, self.cam)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)

        # detect_for_video demands strictly increasing integer millisecond stamps.
        ts_ms = max(int(t * 1000.0), self._last_ts_ms + 1)
        self._last_ts_ms = ts_ms

        out = TrackFrame(t=t, image=frame_bgr)

        if self.hands is not None:
            res = self.hands.detect_for_video(image, ts_ms)
            seen: dict[str, int] = {}
            for i, lms in enumerate(res.hand_landmarks):
                label = "Unknown"
                score = 1.0
                if res.handedness and i < len(res.handedness) and res.handedness[i]:
                    label = res.handedness[i][0].category_name
                    score = res.handedness[i][0].score
                n = seen.get(label, 0)
                seen[label] = n + 1
                key = f"{label}{n}"
                pts = np.array([[p.x, p.y] for p in lms], dtype=np.float32)
                out.hands.append(Hand(self._smooth_hand(key, pts, t), label, score))
            # Drop filters for hands that left frame, so a returning hand does not
            # snap in from wherever it was last seen.
            live = {f"{h.handedness}{i}" for i, h in enumerate(out.hands)}
            for k in list(self._hand_filters):
                if k not in live and k not in seen:
                    self._hand_filters.pop(k, None)

        if self.pose is not None:
            res = self.pose.detect_for_video(image, ts_ms)
            if res.pose_landmarks:
                lms = res.pose_landmarks[0]
                pts = np.array([[p.x, p.y] for p in lms], dtype=np.float32)
                out.pose = self._pose_filter(pts, t)
                out.pose_visibility = np.array([p.visibility for p in lms], dtype=np.float32)
            else:
                self._pose_filter.reset()
            if res.segmentation_masks:
                out.mask = np.asarray(res.segmentation_masks[0].numpy_view(), dtype=np.float32)

        return out

    def close(self) -> None:
        # Close explicitly. Letting these be collected at interpreter shutdown
        # raises a noisy TypeError from MediaPipe's own __del__.
        for obj in (self.hands, self.pose):
            try:
                if obj is not None:
                    obj.close()
            except Exception:
                pass
        self.hands = self.pose = None


class TrackStream:
    """Runs capture + tracking on a background thread.

    Tracking costs 25-50 ms a frame on CPU. If the render loop waited for it,
    the projector would run at tracking rate and every effect would stutter.
    Instead the renderer always draws at display rate against the most recent
    TrackFrame, and tracking updates it whenever it can.
    """

    def __init__(self, source: FrameSource, tracker: Tracker):
        self.source = source
        self.tracker = tracker
        self._lock = threading.Lock()
        self._latest: TrackFrame | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True, name="tracking")
        self._t0 = time.monotonic()
        self.frames = 0
        self.track_ms = 0.0
        self.error: BaseException | None = None

    def start(self) -> "TrackStream":
        self._thread.start()
        return self

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                frame = self.source.read()
                if frame is None:
                    time.sleep(0.005)
                    continue
                t = time.monotonic() - self._t0
                t0 = time.perf_counter()
                tf = self.tracker.process(frame, t)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self._latest = tf
                    self.frames += 1
                    self.track_ms += (dt_ms - self.track_ms) * 0.1
        except BaseException as exc:      # surfaced by run.py, never swallowed
            self.error = exc

    def read(self) -> TrackFrame | None:
        with self._lock:
            return self._latest

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.tracker.close()
        self.source.close()
