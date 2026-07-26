"""Configuration loading. Everything tunable lives in config.toml."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class CameraCfg:
    index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    # IR cameras deliver a low-contrast grey image. These lift it into something
    # MediaPipe was trained to recognise. Turn ir_boost off for a normal RGB webcam.
    ir_boost: bool = True
    clahe_clip: float = 3.0
    gamma: float = 0.75
    flip_horizontal: bool = True


@dataclass
class TrackingCfg:
    hands: bool = True
    pose: bool = True
    segmentation: bool = True
    max_hands: int = 2
    hand_confidence: float = 0.5
    pose_confidence: float = 0.5
    # One Euro filter. Lower min_cutoff = smoother but laggier.
    smooth_min_cutoff: float = 1.2
    smooth_beta: float = 0.03


@dataclass
class DisplayCfg:
    width: int = 1280
    height: int = 720
    monitor: int = 0          # which monitor to go fullscreen on (0 = primary)
    fullscreen: bool = False
    vsync: bool = True
    # Gate all output to the performer's silhouette. Essential for projecting
    # onto a body: it stops the projector from blasting the background.
    body_gate: bool = False
    body_gate_feather: float = 0.02


@dataclass
class PortalCfg:
    enabled: bool = True
    # Thumb-to-index distance, measured in HAND SPANS (wrist to middle knuckle)
    # so the gesture reads the same wherever the performer stands. Roughly:
    # 0.2 = fingers touching, 1.4 = fully spread.
    open_min: float = 0.45
    open_max: float = 1.25
    radius_scale: float = 0.55
    # Grows the tear about its own centre. 1.0 is the literal fingertip gap,
    # which is small on a projected wall; 2-3 usually reads better.
    size_scale: float = 2.2
    noise_scale: float = 220.0
    aberration: float = 0.006
    rim: float = 0.9
    gain: float = 1.0


@dataclass
class RingCfg:
    enabled: bool = True
    center_x: float = 0.5
    center_y: float = 0.45
    radius: float = 0.17
    thickness: float = 0.012
    burst_particles: int = 260
    burst_cooldown: float = 0.45
    gain: float = 1.0


@dataclass
class CrackCfg:
    enabled: bool = True
    # Hand spans per second. A deliberate swipe runs 12-25; ordinary dancing
    # sits under 6. Raise this if cracks fire on their own, lower it if you
    # have to swing unnaturally hard to get one.
    speed_trigger: float = 9.0
    cooldown: float = 0.55
    max_impacts: int = 8
    shards: int = 9
    growth: float = 3.2       # higher = cracks race outward faster
    max_length: float = 0.30
    decay: float = 0.988      # per-frame persistence of drawn cracks
    gain: float = 1.0


@dataclass
class VirusCfg:
    enabled: bool = True
    # Gray-Scott reaction-diffusion parameters. These two are the whole character
    # of the pattern; feed 0.037 / kill 0.06 gives spreading mitosis-like blobs.
    feed: float = 0.037
    kill: float = 0.06
    diffuse_a: float = 0.20
    diffuse_b: float = 0.10
    substeps: int = 6
    resolution_scale: float = 0.5
    # Multiplier applied to the infection every substep. 1.0 means it never
    # recedes once seeded (press R to clear). Try 0.9995 if you want the body
    # to heal on its own over roughly half a minute.
    heal: float = 1.0
    # Fingertip-to-torso distance that counts as touching, in hand spans, plus
    # how long it has to be held. The dwell is what stops an arm resting near
    # the hip from infecting the performer by accident.
    contact_distance: float = 0.35
    contact_dwell: float = 0.30
    seed_radius: float = 0.02
    gain: float = 1.0


@dataclass
class GlitchCfg:
    enabled: bool = True
    block_amount: float = 0.35
    rgb_split: float = 0.004
    scanline: float = 0.12
    vignette: float = 0.35
    dither: float = 0.012
    energy_gain: float = 1.0


@dataclass
class OscCfg:
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 7000


@dataclass
class Config:
    camera: CameraCfg = field(default_factory=CameraCfg)
    tracking: TrackingCfg = field(default_factory=TrackingCfg)
    display: DisplayCfg = field(default_factory=DisplayCfg)
    portal: PortalCfg = field(default_factory=PortalCfg)
    ring: RingCfg = field(default_factory=RingCfg)
    crack: CrackCfg = field(default_factory=CrackCfg)
    virus: VirusCfg = field(default_factory=VirusCfg)
    glitch: GlitchCfg = field(default_factory=GlitchCfg)
    osc: OscCfg = field(default_factory=OscCfg)


def _apply(obj: Any, data: dict) -> None:
    known = {f.name: f for f in fields(obj)}
    for key, value in data.items():
        if key not in known:
            raise KeyError(f"unknown config key: {key}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _apply(current, value)
        else:
            setattr(obj, key, type(current)(value) if current is not None else value)


def load(path: str | Path | None = None) -> Config:
    cfg = Config()
    path = Path(path) if path else ROOT / "config.toml"
    if path.exists():
        with open(path, "rb") as fh:
            _apply(cfg, tomllib.load(fh))
    return cfg
