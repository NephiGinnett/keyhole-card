"""CPU particle pool for the ring-crossing bursts.

A few thousand particles in numpy costs well under a millisecond, and keeping
them on the CPU means the spawn rules live next to the trigger that fires them.
Move this to transform feedback only if you ever need tens of thousands.
"""
from __future__ import annotations

import numpy as np


class ParticlePool:
    def __init__(self, capacity: int = 4096, lifetime: float = 1.1, drag: float = 2.4):
        self.capacity = capacity
        self.lifetime = lifetime
        self.drag = drag
        self.pos = np.zeros((capacity, 2), dtype=np.float32)
        self.vel = np.zeros((capacity, 2), dtype=np.float32)
        self.life = np.zeros(capacity, dtype=np.float32)
        self.seed = np.zeros(capacity, dtype=np.float32)
        self._cursor = 0

    def spawn(self, pos: np.ndarray, direction: np.ndarray, count: int,
              speed: float = 0.55, spread: float = 1.15) -> None:
        count = int(min(count, self.capacity))
        if count <= 0:
            return
        idx = (np.arange(count) + self._cursor) % self.capacity
        self._cursor = int((self._cursor + count) % self.capacity)

        base = float(np.arctan2(direction[1], direction[0]))
        ang = base + (np.random.rand(count).astype(np.float32) - 0.5) * spread
        # Heavy-tailed speeds: most sparks stay near the ring, a few shoot out.
        mag = speed * (0.25 + 0.75 * np.random.rand(count).astype(np.float32) ** 2.2)

        self.pos[idx] = pos.astype(np.float32)
        self.pos[idx] += (np.random.rand(count, 2).astype(np.float32) - 0.5) * 0.012
        self.vel[idx] = np.stack([np.cos(ang) * mag, np.sin(ang) * mag], axis=1)
        self.life[idx] = 1.0
        self.seed[idx] = np.random.rand(count).astype(np.float32)

    def update(self, dt: float) -> None:
        if dt <= 0.0:
            return
        alive = self.life > 0.0
        if not alive.any():
            return
        self.pos[alive] += self.vel[alive] * dt
        self.vel[alive] *= max(0.0, 1.0 - self.drag * dt)
        self.vel[alive, 1] -= 0.10 * dt        # a little drift, GL space is y-up
        self.life[alive] -= dt / self.lifetime
        np.clip(self.life, 0.0, 1.0, out=self.life)

    def buffer(self) -> np.ndarray:
        """Interleaved (x, y, life, seed) for the live particles only."""
        alive = self.life > 0.0
        n = int(alive.sum())
        if n == 0:
            return np.zeros((0, 4), dtype=np.float32)
        out = np.empty((n, 4), dtype=np.float32)
        out[:, 0:2] = self.pos[alive]
        out[:, 2] = self.life[alive]
        out[:, 3] = self.seed[alive]
        return out
