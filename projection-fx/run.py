#!/usr/bin/env python3
"""Live rig.

    python run.py --synthetic          no camera needed, fake performer
    python run.py                      camera 0
    python run.py --video take.mp4     iterate against a recorded take
    python run.py --fullscreen --monitor 1
    python run.py --calibrate          align camera to projector

The GL window is the projector feed and holds nothing but the effects. All
diagnostics live in a separate OpenCV window on the operator's screen.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import moderngl

from pfx import calibrate as calib
from pfx import config as cfgmod
from pfx import debug
from pfx.renderer import Renderer, load_shader, to_gl
from pfx.signals import SignalEngine
from pfx.synthetic import SyntheticStream
from pfx.types import INDEX_TIP

WINDOW_TITLE = "projection-fx"


def open_window(cfg, fullscreen: bool, monitor_index: int):
    import glfw

    if not glfw.init():
        raise RuntimeError(
            "GLFW could not start. On a headless machine there is no window to open — "
            "use `python tools/preview.py` instead."
        )
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, glfw.TRUE)

    monitors = glfw.get_monitors()
    mon = None
    w, h = cfg.display.width, cfg.display.height
    if fullscreen and monitors:
        mon = monitors[min(monitor_index, len(monitors) - 1)]
        mode = glfw.get_video_mode(mon)
        w, h = mode.size.width, mode.size.height

    win = glfw.create_window(w, h, WINDOW_TITLE, mon, None)
    if not win:
        glfw.terminate()
        raise RuntimeError("could not create a GL window")
    glfw.make_context_current(win)
    glfw.swap_interval(1 if cfg.display.vsync else 0)
    return glfw, win, monitors


class App:
    def __init__(self, args):
        self.args = args
        self.cfg = cfgmod.load(args.config)
        if args.width:
            self.cfg.display.width = args.width
        if args.height:
            self.cfg.display.height = args.height

        self.glfw, self.win, self.monitors = open_window(
            self.cfg, args.fullscreen, args.monitor
        )
        self.ctx = moderngl.create_context()
        self.fullscreen = args.fullscreen
        self.monitor_index = args.monitor

        size = self.glfw.get_framebuffer_size(self.win)
        self.size = size

        H = calib.load()
        if H is None:
            H = np.eye(3)
            self.calib_warning = "no calibration.json - press C to align camera to projector"
        else:
            self.calib_warning = ""

        self.renderer = Renderer(self.ctx, self.cfg, size, homography=H)
        self.engine = SignalEngine(self.cfg, homography=H)

        self.stream = self._make_stream()
        self.stream.start()

        # Calibration pass, built lazily-ish but cheap enough to always have.
        self.prog_calib = self.ctx.program(
            vertex_shader=load_shader("quad.vert"),
            fragment_shader=load_shader("calib.frag"),
        )
        quad = np.array([-1, -1, 3, -1, -1, 3], dtype="f4")
        self.calib_vbo = self.ctx.buffer(quad.tobytes())
        self.calib_vao = self.ctx.vertex_array(
            self.prog_calib, [(self.calib_vbo, "2f", "in_pos")]
        )

        self.calibrating = bool(args.calibrate)
        self.calib_active = 0
        self.calib_points: list[np.ndarray | None] = [None] * 4

        self.show_debug = not args.no_debug
        self.running = True
        self.frames = 0
        self.fps = 0.0
        self._last_track_frames = 0
        self._track_fps = 0.0
        self._fps_t = time.perf_counter()
        self._t0 = time.monotonic()
        self._last_speed = 0.0

        self.osc = None
        if self.cfg.osc.enabled:
            from pfx.osc_out import OscSender
            self.osc = OscSender(self.cfg.osc.host, self.cfg.osc.port)
            print(f"OSC -> {self.cfg.osc.host}:{self.cfg.osc.port}")

        self.glfw.set_key_callback(self.win, self._on_key)
        print(debug.help_text())

    def _make_stream(self):
        if self.args.synthetic:
            print("source: synthetic performer (no camera)")
            return SyntheticStream()
        from pfx.sources import CameraSource, VideoSource
        from pfx.tracking import Tracker, TrackStream

        if self.args.video:
            print(f"source: {self.args.video}")
            source = VideoSource(self.args.video, self.cfg.camera)
        else:
            if self.args.camera is not None:
                self.cfg.camera.index = self.args.camera
            source = CameraSource(self.cfg.camera)
            print(f"source: camera {self.cfg.camera.index} {source.actual_settings()}")
        return TrackStream(source, Tracker(self.cfg.camera, self.cfg.tracking)).start()

    # -- input --------------------------------------------------------------
    def _on_key(self, win, key, scancode, action, mods):
        g = self.glfw
        if action not in (g.PRESS, g.REPEAT):
            return
        cfg = self.cfg

        if key == g.KEY_ESCAPE:
            if self.calibrating:
                self.calibrating = False
            else:
                self.running = False
        elif key == g.KEY_1:
            cfg.portal.enabled = not cfg.portal.enabled
        elif key == g.KEY_2:
            cfg.ring.enabled = not cfg.ring.enabled
        elif key == g.KEY_3:
            cfg.crack.enabled = not cfg.crack.enabled
        elif key == g.KEY_4:
            cfg.virus.enabled = not cfg.virus.enabled
        elif key == g.KEY_B:
            cfg.glitch.enabled = not cfg.glitch.enabled
        elif key == g.KEY_G:
            cfg.display.body_gate = not cfg.display.body_gate
        elif key == g.KEY_R:
            self.renderer.reset()
            self.engine.state.impacts.clear()
        elif key == g.KEY_LEFT_BRACKET:
            cfg.crack.speed_trigger = max(1.0, cfg.crack.speed_trigger - 0.5)
            print(f"crack threshold {cfg.crack.speed_trigger:.1f} spans/s")
        elif key == g.KEY_RIGHT_BRACKET:
            cfg.crack.speed_trigger += 0.5
            print(f"crack threshold {cfg.crack.speed_trigger:.1f} spans/s")
        elif key == g.KEY_MINUS:
            cfg.portal.size_scale = max(0.5, cfg.portal.size_scale - 0.2)
            print(f"portal size {cfg.portal.size_scale:.1f}")
        elif key == g.KEY_EQUAL:
            cfg.portal.size_scale += 0.2
            print(f"portal size {cfg.portal.size_scale:.1f}")
        elif key == g.KEY_S:
            self._screenshot()
        elif key == g.KEY_D:
            self.show_debug = not self.show_debug
            if not self.show_debug:
                cv2.destroyAllWindows()
        elif key == g.KEY_C:
            self.calibrating = not self.calibrating
            if self.calibrating:
                self.calib_active = 0
                self.calib_points = [None] * 4
                print("calibration: put a fingertip on the pulsing target, press SPACE")
        elif key == g.KEY_SPACE and self.calibrating:
            self._capture_calibration_point()
        elif key == g.KEY_BACKSPACE and self.calibrating:
            self.calib_points[self.calib_active] = None
            self.calib_active = max(0, self.calib_active - 1)
        elif key == g.KEY_TAB:
            self._cycle_monitor()
        elif key == g.KEY_F:
            self._toggle_fullscreen()

    def _cycle_monitor(self):
        if len(self.monitors) < 2:
            print("only one monitor detected")
            return
        self.monitor_index = (self.monitor_index + 1) % len(self.monitors)
        print(f"monitor {self.monitor_index}")
        if self.fullscreen:
            self._apply_fullscreen(True)

    def _toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        self._apply_fullscreen(self.fullscreen)

    def _apply_fullscreen(self, on: bool):
        g = self.glfw
        if on and self.monitors:
            mon = self.monitors[min(self.monitor_index, len(self.monitors) - 1)]
            mode = g.get_video_mode(mon)
            g.set_window_monitor(self.win, mon, 0, 0,
                                 mode.size.width, mode.size.height, mode.refresh_rate)
        else:
            g.set_window_monitor(self.win, None, 80, 80,
                                 self.cfg.display.width, self.cfg.display.height, 0)
        self._resize_if_needed(force=True)

    def _resize_if_needed(self, force: bool = False):
        size = self.glfw.get_framebuffer_size(self.win)
        if size == self.size and not force:
            return
        if size[0] < 8 or size[1] < 8:
            return
        self.size = size
        # Rebuilding is the honest option: every feedback buffer is tied to the
        # old resolution. Cracks and infection in progress are lost on resize.
        H = self.renderer.H
        self.renderer = Renderer(self.ctx, self.cfg, size, homography=H)

    # -- calibration --------------------------------------------------------
    def _capture_calibration_point(self):
        tf = self.stream.read()
        if tf is None or not tf.hands:
            print("  no hand visible - hold your hand still in shot and try again")
            return
        # Whichever index fingertip is highest confidence; with one hand up
        # during calibration this is unambiguous.
        tip = tf.hands[0].points[INDEX_TIP].astype(np.float64)
        self.calib_points[self.calib_active] = tip
        print(f"  target {self.calib_active + 1}/4 captured at camera {tip.round(3)}")
        if self.calib_active < 3:
            self.calib_active += 1
        else:
            self._finish_calibration()

    def _finish_calibration(self):
        if any(p is None for p in self.calib_points):
            print("  need all four points")
            return
        src = np.array(self.calib_points, dtype=np.float64)
        H = calib.solve_homography(src, calib.TARGETS)
        err = calib.residuals(H, src, calib.TARGETS)
        path = calib.save(H, {"max_residual": float(err.max()),
                              "captured": time.strftime("%Y-%m-%d %H:%M:%S")})
        self.renderer.set_homography(H)
        self.engine.set_homography(H)
        self.calibrating = False
        self.calib_warning = ""
        print(f"  saved {path}, max reprojection error {err.max():.4f} "
              f"({'good' if err.max() < 0.02 else 'redo this - too high'})")

    def _draw_calibration(self, t: float):
        captured = sum(1 << i for i, p in enumerate(self.calib_points) if p is not None)
        p = self.prog_calib
        p["uRes"].value = self.size
        p["uTargets"].write(np.ascontiguousarray(
            np.array([to_gl(t_)[0] for t_ in calib.TARGETS]), dtype="f4").tobytes())
        p["uActive"].value = self.calib_active
        p["uCaptured"].value = captured
        p["uTime"].value = t
        self.ctx.screen.use()
        self.ctx.clear(0.0, 0.0, 0.0, 1.0)
        self.ctx.disable(moderngl.BLEND)
        self.calib_vao.render(moderngl.TRIANGLES, vertices=3)

    # -- main loop ----------------------------------------------------------
    def _screenshot(self):
        out = Path(__file__).parent / "captures"
        out.mkdir(exist_ok=True)
        w, h = self.size
        raw = self.ctx.screen.read(components=3, alignment=1)
        img = np.flipud(np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3))
        path = out / f"shot_{time.strftime('%H%M%S')}.png"
        cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"  wrote {path}")

    def run(self):
        g = self.glfw
        last = time.perf_counter()
        while self.running and not g.window_should_close(self.win):
            g.poll_events()
            self._resize_if_needed()

            if getattr(self.stream, "error", None) is not None:
                raise self.stream.error

            now = time.monotonic() - self._t0
            frame_t = time.perf_counter()
            dt = min(frame_t - last, 0.1)
            last = frame_t

            tf = self.stream.read()
            state = self.engine.update(tf, now)
            self._last_speed = self.engine.last_speed
            if self.osc is not None:
                self.osc.publish(tf, state)

            if self.calibrating:
                self._draw_calibration(now)
            else:
                self.renderer.render(state, target=self.ctx.screen, dt=dt)

            g.swap_buffers(self.win)
            self.frames += 1
            self._update_stats(frame_t)

            if self.show_debug:
                self._draw_debug(tf, state)

        self.shutdown()

    def _update_stats(self, now: float):
        if now - self._fps_t >= 0.5:
            elapsed = now - self._fps_t
            self.fps = self.frames / elapsed
            tf_count = getattr(self.stream, "frames", 0)
            self._track_fps = (tf_count - self._last_track_frames) / elapsed
            self._last_track_frames = tf_count
            self.frames = 0
            self._fps_t = now

    def _draw_debug(self, tf, state):
        stats = {
            "fps": self.fps,
            "track_fps": self._track_fps,
            "track_ms": getattr(self.stream, "track_ms", 0.0),
            "hands": len(tf.hands) if tf else 0,
            "pose": bool(tf and tf.pose is not None),
            "mask": bool(tf and tf.mask is not None),
            "speed": self._last_speed,
            "warning": ("CALIBRATING - fingertip on the pulsing target, SPACE to capture"
                        if self.calibrating else self.calib_warning),
        }
        img = debug.render_overlay(tf, state, self.cfg, stats)
        cv2.imshow("projection-fx / tracking", img)
        if cv2.waitKey(1) & 0xFF == 27:
            self.running = False

    def shutdown(self):
        try:
            self.stream.stop()
        except Exception:
            pass
        if self.osc is not None:
            self.osc.close()
        cv2.destroyAllWindows()
        self.glfw.terminate()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="fake performer, no camera")
    ap.add_argument("--video", default=None, help="run against a recorded clip")
    ap.add_argument("--camera", type=int, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--monitor", type=int, default=0)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--no-debug", action="store_true", help="hide the diagnostic window")
    args = ap.parse_args()

    try:
        App(args).run()
    except KeyboardInterrupt:
        pass
    except FileNotFoundError as exc:
        print(f"\n{exc}\n", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
