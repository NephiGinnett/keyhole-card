"""One Euro filter.

Raw MediaPipe landmarks jitter by a few pixels every frame even when a hand is
perfectly still. Projected large, that jitter is the single most amateur-looking
thing in the whole rig. A plain low-pass filter fixes the jitter but adds lag
you can feel on fast moves; One Euro adapts, smoothing hard when slow and
loosening up when fast, which is exactly the trade a dancer needs.

Casiez, Roussel, Vogel (2012).
"""
from __future__ import annotations

import numpy as np


class OneEuro:
    """Filters an array of any shape. Feed it the same shape every call."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: np.ndarray | None = None
        self._dx_prev: np.ndarray | None = None
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self._x_prev is None or self._t_prev is None or x.shape != self._x_prev.shape:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = t
            return x

        dt = t - self._t_prev
        if dt <= 0.0:
            return self._x_prev
        self._t_prev = t

        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        # Vectorised alpha: cutoff varies per component.
        tau = 1.0 / (2.0 * np.pi * np.maximum(cutoff, 1e-6))
        a = 1.0 / (1.0 + tau / dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        return x_hat

    def velocity(self) -> np.ndarray | None:
        """Smoothed derivative, in units per second. Drives the crack trigger."""
        return self._dx_prev
