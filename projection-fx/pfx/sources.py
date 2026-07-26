"""Image sources: a live camera, a recorded file, or nothing at all."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from .config import CameraCfg


class FrameSource:
    def read(self) -> np.ndarray | None:
        raise NotImplementedError

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class CameraSource(FrameSource):
    """A webcam, IR-modified or otherwise."""

    def __init__(self, cfg: CameraCfg):
        self.cfg = cfg
        self.cap = cv2.VideoCapture(cfg.index)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"could not open camera index {cfg.index}. "
                "Run `python tools/check_env.py --list-cameras` to see what is available."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
        self.cap.set(cv2.CAP_PROP_FPS, cfg.fps)
        # A large driver-side buffer is latency you cannot get back.
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def read(self) -> np.ndarray | None:
        ok, frame = self.cap.read()
        if not ok:
            return None
        if self.cfg.flip_horizontal:
            frame = cv2.flip(frame, 1)
        return frame

    def actual_settings(self) -> dict:
        return {
            "width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": self.cap.get(cv2.CAP_PROP_FPS),
        }

    def close(self) -> None:
        self.cap.release()


class VideoSource(FrameSource):
    """A recorded clip. Use this to iterate on effects from one good take."""

    def __init__(self, path: str | Path, cfg: CameraCfg, loop: bool = True, realtime: bool = True):
        self.path = str(path)
        self.cfg = cfg
        self.loop = loop
        self.realtime = realtime
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open video: {self.path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._next_t = time.monotonic()

    def read(self) -> np.ndarray | None:
        if self.realtime:
            now = time.monotonic()
            if now < self._next_t:
                time.sleep(self._next_t - now)
            self._next_t = max(self._next_t + 1.0 / self.fps, time.monotonic())
        ok, frame = self.cap.read()
        if not ok:
            if not self.loop:
                return None
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            if not ok:
                return None
        if self.cfg.flip_horizontal:
            frame = cv2.flip(frame, 1)
        return frame

    def close(self) -> None:
        self.cap.release()


def prepare_for_tracking(frame_bgr: np.ndarray, cfg: CameraCfg) -> np.ndarray:
    """BGR frame -> RGB uint8, contrast-lifted if it came off an IR sensor.

    An IR feed is effectively single-channel and often sits in a narrow band of
    greys. MediaPipe's models were trained on daylight RGB, so handing them a
    flat grey image costs a lot of detections. CLAHE lifts local contrast
    without blowing out the bright IR hotspots, and the gamma pull brings mid
    tones up. In a dark room this is the difference between tracking and not.
    """
    if not cfg.ir_boost:
        return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    grey = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=(8, 8))
    grey = clahe.apply(grey)
    if abs(cfg.gamma - 1.0) > 1e-3:
        lut = np.clip(((np.arange(256) / 255.0) ** cfg.gamma) * 255.0, 0, 255).astype(np.uint8)
        grey = cv2.LUT(grey, lut)
    return cv2.cvtColor(grey, cv2.COLOR_GRAY2RGB)
