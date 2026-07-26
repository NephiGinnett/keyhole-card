"""Minimal OSC sender, so the tracking layer can drive TouchDesigner instead.

The brief names TouchDesigner as the intended visual environment. This project
implements its own renderer, but the tracking, smoothing and trigger logic are
the genuinely fiddly parts and there is no reason they should be locked to it.
Turn this on and point a TouchDesigner `OSC In CHOP` at the port to get every
landmark and every trigger as channels.

Encoding OSC by hand rather than pulling in python-osc: it is one packet format,
about sixty lines, and it keeps the dependency list short enough to install on
a laptop in a field with bad signal.

Addresses sent per frame:
    /pfx/hands        int     number of hands
    /pfx/hand0        42 f    x,y for all 21 landmarks (same for /pfx/hand1)
    /pfx/hand0/pinch  float   thumb-index distance in hand spans
    /pfx/pose         66 f    x,y for all 33 pose landmarks
    /pfx/energy       float   overall motion energy, 0-1
And on the frame they fire:
    /pfx/crack        x y strength
    /pfx/burst        x y
    /pfx/seed         x y
"""
from __future__ import annotations

import socket
import struct

import numpy as np


def _pad(b: bytes) -> bytes:
    return b + b"\x00" * (4 - len(b) % 4)


def encode(address: str, *args) -> bytes:
    """One OSC message. Supports float, int and str arguments."""
    tags = ","
    body = b""
    for a in args:
        if isinstance(a, (bool, int)):
            tags += "i"
            body += struct.pack(">i", int(a))
        elif isinstance(a, str):
            tags += "s"
            body += _pad(a.encode())
        else:
            tags += "f"
            body += struct.pack(">f", float(a))
    return _pad(address.encode()) + _pad(tags.encode()) + body


class OscSender:
    def __init__(self, host: str = "127.0.0.1", port: int = 7000):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)

    def send(self, address: str, *args) -> None:
        try:
            self.sock.sendto(encode(address, *args), self.addr)
        except OSError:
            # A dropped UDP packet is not worth stalling the render loop for.
            pass

    def publish(self, tf, state) -> None:
        if tf is not None:
            self.send("/pfx/hands", len(tf.hands))
            for i, hand in enumerate(tf.hands[:2]):
                self.send(f"/pfx/hand{i}", *np.asarray(hand.points, dtype=float).ravel())
                self.send(f"/pfx/hand{i}/pinch", hand.pinch)
            if tf.pose is not None:
                self.send("/pfx/pose", *np.asarray(tf.pose, dtype=float).ravel())

        self.send("/pfx/energy", getattr(state, "energy", 0.0))
        for im in getattr(state, "impacts", []):
            if abs(state.t - im.t0) < 1e-3:      # only on the frame it fires
                self.send("/pfx/crack", float(im.pos[0]), float(im.pos[1]), im.strength)
        for pos, _ in getattr(state, "ring_bursts", []):
            self.send("/pfx/burst", float(pos[0]), float(pos[1]))
        for pos in getattr(state, "virus_seeds", []):
            self.send("/pfx/seed", float(pos[0]), float(pos[1]))

    def close(self) -> None:
        self.sock.close()
