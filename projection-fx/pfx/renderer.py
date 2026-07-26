"""The GPU pipeline.

Deliberately decoupled from any window: it takes a moderngl context from
outside. run.py hands it a windowed context, tools/preview.py hands it a
headless one. That is what lets the whole look be reviewed and regression
tested with no projector, no camera and no display attached.

Pass order:
    portal   -> RGBA         (portals + ring, stateless, projector space)
    crack    -> R, ping-pong (feedback, projector space)
    virus    -> RG, ping-pong at reduced res (feedback, CAMERA space)
    particles-> RGBA         (additive points, projector space)
    composite-> screen
"""
from __future__ import annotations

import re
from pathlib import Path

import moderngl
import numpy as np

from .config import Config
from .particles import ParticlePool
from .signals import SceneState

SHADERS = Path(__file__).resolve().parent / "shaders"

# Camera space is y-down (MediaPipe); GL texture space is y-up. This flip
# converts between them and is its own inverse.
FLIP_Y = np.array([[1.0, 0.0, 0.0],
                   [0.0, -1.0, 1.0],
                   [0.0, 0.0, 1.0]], dtype=np.float64)


def load_shader(name: str, _depth: int = 0) -> str:
    """Reads a shader, resolving `#include "file.glsl"` one level deep or more."""
    if _depth > 8:
        raise RuntimeError("shader #include nested too deep")
    src = (SHADERS / name).read_text()

    def sub(m: re.Match) -> str:
        return load_shader(m.group(1), _depth + 1)

    return re.sub(r'^\s*#include\s+"([^"]+)"\s*$', sub, src, flags=re.MULTILINE)


def to_gl(p) -> np.ndarray:
    """Projector/camera UV (y-down) -> GL UV (y-up)."""
    p = np.atleast_2d(np.asarray(p, dtype=np.float32))
    out = p.copy()
    out[:, 1] = 1.0 - out[:, 1]
    return out


class Renderer:
    def __init__(self, ctx: moderngl.Context, cfg: Config, size: tuple[int, int],
                 homography: np.ndarray | None = None):
        self.ctx = ctx
        self.cfg = cfg
        self.size = size
        self.particles = ParticlePool()
        self._prev_t = 0.0

        H = np.eye(3) if homography is None else np.asarray(homography, dtype=np.float64)
        self.set_homography(H)

        vert = load_shader("quad.vert")
        self.prog_portal = ctx.program(vertex_shader=vert, fragment_shader=load_shader("portal.frag"))
        self.prog_crack = ctx.program(vertex_shader=vert, fragment_shader=load_shader("crack.frag"))
        self.prog_virus = ctx.program(vertex_shader=vert, fragment_shader=load_shader("virus.frag"))
        self.prog_comp = ctx.program(vertex_shader=vert, fragment_shader=load_shader("composite.frag"))
        self.prog_parts = ctx.program(vertex_shader=load_shader("particles.vert"),
                                      fragment_shader=load_shader("particles.frag"))

        quad = np.array([-1, -1, 3, -1, -1, 3], dtype="f4")
        self.vbo = ctx.buffer(quad.tobytes())
        self.vao_portal = ctx.vertex_array(self.prog_portal, [(self.vbo, "2f", "in_pos")])
        self.vao_crack = ctx.vertex_array(self.prog_crack, [(self.vbo, "2f", "in_pos")])
        self.vao_virus = ctx.vertex_array(self.prog_virus, [(self.vbo, "2f", "in_pos")])
        self.vao_comp = ctx.vertex_array(self.prog_comp, [(self.vbo, "2f", "in_pos")])

        self.pbuf = ctx.buffer(reserve=self.particles.capacity * 4 * 4)
        self.vao_parts = ctx.vertex_array(
            self.prog_parts, [(self.pbuf, "2f 1f 1f", "in_pos", "in_life", "in_seed")]
        )

        w, h = size
        self.portal_tex = ctx.texture((w, h), 4, dtype="f2")
        self.portal_fbo = ctx.framebuffer([self.portal_tex])
        self.parts_tex = ctx.texture((w, h), 4, dtype="f2")
        self.parts_fbo = ctx.framebuffer([self.parts_tex])

        self.crack_tex = [ctx.texture((w, h), 1, dtype="f2") for _ in range(2)]
        self.crack_fbo = [ctx.framebuffer([t]) for t in self.crack_tex]

        vw = max(64, int(cfg.camera.width * cfg.virus.resolution_scale))
        vh = max(64, int(cfg.camera.height * cfg.virus.resolution_scale))
        self.virus_size = (vw, vh)
        self.virus_tex = [ctx.texture((vw, vh), 2, dtype="f4") for _ in range(2)]
        self.virus_fbo = [ctx.framebuffer([t]) for t in self.virus_tex]

        self.comp_tex = ctx.texture((w, h), 4)
        self.comp_fbo = ctx.framebuffer([self.comp_tex])

        for t in (*self.crack_tex, self.portal_tex, self.parts_tex, self.comp_tex):
            t.repeat_x = t.repeat_y = False
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
        for t in self.virus_tex:
            t.repeat_x = t.repeat_y = False
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)

        self.mask_tex = ctx.texture((8, 8), 1, dtype="f4")
        self.mask_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.mask_tex.repeat_x = self.mask_tex.repeat_y = False
        self._mask_shape: tuple[int, int] | None = None
        self._has_mask = False

        self.reset()

    # -- setup --------------------------------------------------------------
    def set_homography(self, H: np.ndarray) -> None:
        """H maps camera-normalised (y-down) -> projector UV (y-down)."""
        self.H = np.asarray(H, dtype=np.float64)
        cam_from_proj = FLIP_Y @ np.linalg.inv(self.H) @ FLIP_Y
        self._cam_from_proj = cam_from_proj.astype("f4")

    def reset(self) -> None:
        """Clear all feedback state. Bound to R at runtime.

        The finish() after each clear is not superstition. Clearing several
        framebuffers back to back with no draw call between them lets the
        driver batch the clears, and at least one of them gets dropped —
        observed on Mesa/llvmpipe, where R would leave the older of the two
        ping-pong buffers still holding cracks, which then reappeared on the
        next swap. Reset happens on a keypress, so the stall costs nothing.
        """
        for fbo in self.crack_fbo:
            fbo.clear(0.0, 0.0, 0.0, 1.0)
            self.ctx.finish()
        for fbo in self.virus_fbo:
            fbo.clear(1.0, 0.0, 0.0, 1.0)        # A=1, B=0: clean substrate
            self.ctx.finish()
        self.particles.life[:] = 0.0
        self._crack_i = 0
        self._virus_i = 0

    # -- helpers ------------------------------------------------------------
    @staticmethod
    def _set(prog: moderngl.Program, name: str, value) -> None:
        u = prog.get(name, None)
        if u is None:
            return
        if isinstance(value, np.ndarray):
            u.write(np.ascontiguousarray(value, dtype="f4").tobytes())
        else:
            u.value = value

    def _upload_mask(self, mask: np.ndarray | None) -> None:
        if mask is None:
            self._has_mask = False
            return
        m = np.ascontiguousarray(np.flipud(mask), dtype="f4")
        shape = m.shape[:2]
        if shape != self._mask_shape:
            self.mask_tex.release()
            self.mask_tex = self.ctx.texture((shape[1], shape[0]), 1, dtype="f4")
            self.mask_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
            self.mask_tex.repeat_x = self.mask_tex.repeat_y = False
            self._mask_shape = shape
        self.mask_tex.write(m.tobytes())
        self._has_mask = True

    # -- passes -------------------------------------------------------------
    def _pass_portal(self, st: SceneState) -> None:
        cfg = self.cfg
        n = min(len(st.portals), 4)
        a = np.zeros((4, 2), dtype="f4")
        b = np.zeros((4, 2), dtype="f4")
        s = np.zeros(4, dtype="f4")
        for i, (pa, pb, ps) in enumerate(st.portals[:4]):
            a[i] = to_gl(pa)[0]
            b[i] = to_gl(pb)[0]
            s[i] = ps

        p = self.prog_portal
        self._set(p, "uRes", self.size)
        self._set(p, "uTime", st.t)
        self._set(p, "uCount", n)
        self._set(p, "uA", a)
        self._set(p, "uB", b)
        self._set(p, "uS", s)
        self._set(p, "uRadiusScale", cfg.portal.radius_scale)
        self._set(p, "uSizeScale", cfg.portal.size_scale)
        self._set(p, "uNoiseScale", cfg.portal.noise_scale)
        self._set(p, "uAberration", cfg.portal.aberration)
        self._set(p, "uRim", cfg.portal.rim)
        self._set(p, "uGain", cfg.portal.gain if cfg.portal.enabled else 0.0)
        self._set(p, "uRingOn", 1 if cfg.ring.enabled else 0)
        self._set(p, "uRingC", tuple(to_gl([cfg.ring.center_x, cfg.ring.center_y])[0]))
        self._set(p, "uRingR", cfg.ring.radius)
        self._set(p, "uRingT", cfg.ring.thickness)
        self._set(p, "uRingGain", cfg.ring.gain)

        self.portal_fbo.use()
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.ctx.disable(moderngl.BLEND)
        self.vao_portal.render(moderngl.TRIANGLES, vertices=3)

    def _pass_crack(self, st: SceneState) -> None:
        cfg = self.cfg.crack
        n = min(len(st.impacts), 8)
        pos = np.zeros((8, 2), dtype="f4")
        age = np.zeros(8, dtype="f4")
        seed = np.zeros(8, dtype="f4")
        strength = np.zeros(8, dtype="f4")
        for i, im in enumerate(st.impacts[-8:]):
            pos[i] = to_gl(im.pos)[0]
            age[i] = max(st.t - im.t0, 0.0)
            seed[i] = im.seed
            strength[i] = im.strength

        src = self._crack_i
        dst = 1 - src
        p = self.prog_crack
        self.crack_tex[src].use(0)
        self._set(p, "uPrev", 0)
        self._set(p, "uRes", self.size)
        self._set(p, "uDecay", cfg.decay if cfg.enabled else 0.90)
        self._set(p, "uCount", n if cfg.enabled else 0)
        self._set(p, "uPos", pos)
        self._set(p, "uAge", age)
        self._set(p, "uSeed", seed)
        self._set(p, "uStr", strength)
        self._set(p, "uShards", cfg.shards)
        self._set(p, "uGrowth", cfg.growth)
        self._set(p, "uMaxLen", cfg.max_length)

        self.crack_fbo[dst].use()
        self.ctx.disable(moderngl.BLEND)
        self.vao_crack.render(moderngl.TRIANGLES, vertices=3)
        self._crack_i = dst

    def _pass_virus(self, st: SceneState) -> None:
        cfg = self.cfg.virus
        if not cfg.enabled:
            return
        seeds = np.zeros((8, 2), dtype="f4")
        n = min(len(st.virus_seeds), 8)
        for i, sp in enumerate(st.virus_seeds[:8]):
            seeds[i] = to_gl(sp)[0]

        p = self.prog_virus
        vw, vh = self.virus_size
        self._set(p, "uTexel", (1.0 / vw, 1.0 / vh))
        self._set(p, "uFeed", cfg.feed)
        self._set(p, "uKill", cfg.kill)
        self._set(p, "uDA", cfg.diffuse_a)
        self._set(p, "uDB", cfg.diffuse_b)
        self._set(p, "uDt", 1.0)          # fixed: Gray-Scott destabilises otherwise
        self._set(p, "uHeal", cfg.heal)
        self._set(p, "uSeed", seeds)
        self._set(p, "uSeedR", cfg.seed_radius)
        self._set(p, "uHasMask", 1 if self._has_mask else 0)
        self.mask_tex.use(1)
        self._set(p, "uMask", 1)

        self.ctx.disable(moderngl.BLEND)
        for step in range(max(1, cfg.substeps)):
            src = self._virus_i
            dst = 1 - src
            self.virus_tex[src].use(0)
            self._set(p, "uPrev", 0)
            # Seed only on the first substep, or a held contact saturates.
            self._set(p, "uSeedCount", n if step == 0 else 0)
            self.virus_fbo[dst].use()
            self.vao_virus.render(moderngl.TRIANGLES, vertices=3)
            self._virus_i = dst

    def _pass_particles(self, st: SceneState, dt: float) -> None:
        cfg = self.cfg.ring
        for pos, direction in st.ring_bursts:
            self.particles.spawn(to_gl(pos)[0], to_gl(direction)[0] * np.array([1.0, -1.0]),
                                 cfg.burst_particles)
        self.particles.update(dt)

        data = self.particles.buffer()
        self.parts_fbo.use()
        self.ctx.clear(0.0, 0.0, 0.0, 0.0)
        if len(data) == 0:
            return
        self.pbuf.write(np.ascontiguousarray(data, dtype="f4").tobytes())
        self._set(self.prog_parts, "uSize", max(3.0, self.size[1] * 0.012))
        self.ctx.enable(moderngl.BLEND)
        self.ctx.blend_func = moderngl.ONE, moderngl.ONE
        self.vao_parts.render(moderngl.POINTS, vertices=len(data))
        self.ctx.disable(moderngl.BLEND)

    def _pass_composite(self, st: SceneState, target: moderngl.Framebuffer) -> None:
        cfg = self.cfg
        p = self.prog_comp
        self.portal_tex.use(0)
        self.crack_tex[self._crack_i].use(1)
        self.virus_tex[self._virus_i].use(2)
        self.parts_tex.use(3)
        self.mask_tex.use(4)
        self._set(p, "uPortal", 0)
        self._set(p, "uCrack", 1)
        self._set(p, "uVirus", 2)
        self._set(p, "uParticles", 3)
        self._set(p, "uMask", 4)

        u = p.get("uCamFromProj", None)
        if u is not None:
            u.write(np.ascontiguousarray(self._cam_from_proj.T, dtype="f4").tobytes())

        self._set(p, "uRes", self.size)
        self._set(p, "uTime", st.t)
        self._set(p, "uEnergy", st.energy)
        self._set(p, "uCrackGain", cfg.crack.gain if cfg.crack.enabled else 0.0)
        self._set(p, "uVirusGain", cfg.virus.gain if cfg.virus.enabled else 0.0)
        self._set(p, "uGlitchOn", 1 if cfg.glitch.enabled else 0)
        self._set(p, "uBlock", cfg.glitch.block_amount)
        self._set(p, "uSplit", cfg.glitch.rgb_split)
        self._set(p, "uScanline", cfg.glitch.scanline)
        self._set(p, "uVignette", cfg.glitch.vignette)
        self._set(p, "uDither", cfg.glitch.dither)
        self._set(p, "uBodyGate", 1 if cfg.display.body_gate else 0)
        self._set(p, "uGateFeather", cfg.display.body_gate_feather)
        self._set(p, "uHasMask", 1 if self._has_mask else 0)
        self._set(p, "uExposure", 1.0)
        self._set(p, "uLevels", 32.0)

        target.use()
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.ctx.disable(moderngl.BLEND)
        self.vao_comp.render(moderngl.TRIANGLES, vertices=3)

    # -- entry point --------------------------------------------------------
    def render(self, st: SceneState, target: moderngl.Framebuffer | None = None,
               dt: float | None = None) -> moderngl.Framebuffer:
        if dt is None:
            dt = max(0.0, min(st.t - self._prev_t, 0.1))
        self._prev_t = st.t

        self._upload_mask(st.mask)
        self._pass_portal(st)
        self._pass_crack(st)
        self._pass_virus(st)
        self._pass_particles(st, dt)
        out = target if target is not None else self.comp_fbo
        self._pass_composite(st, out)
        return out

    def read_rgb(self) -> np.ndarray:
        """Composite as an (h, w, 3) uint8 array, flipped back to image order."""
        w, h = self.size
        raw = self.comp_fbo.read(components=3, alignment=1)
        return np.flipud(np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)).copy()
