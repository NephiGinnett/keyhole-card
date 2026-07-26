#!/usr/bin/env python3
"""Environment diagnostic. Run this first, and again whenever something breaks.

    python tools/check_env.py
    python tools/check_env.py --list-cameras
"""
from __future__ import annotations

import argparse
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OK, BAD, WARN = "  ok    ", "  FAIL  ", "  warn  "


def check_imports() -> bool:
    ok = True
    for mod, why in [
        ("numpy", "arrays"),
        ("cv2", "camera capture and the diagnostic window"),
        ("moderngl", "the GPU pipeline"),
        ("mediapipe", "hand and pose tracking"),
        ("glfw", "the projector window (not needed for tools/preview.py)"),
    ]:
        try:
            m = __import__(mod)
            ver = getattr(m, "__version__", "?")
            print(f"{OK}{mod:<12} {ver}")
        except Exception as exc:
            print(f"{BAD}{mod:<12} {exc}  <- needed for {why}")
            ok = False
    return ok


def check_mediapipe_api() -> bool:
    try:
        import mediapipe as mp
        if hasattr(mp, "solutions"):
            print(f"{WARN}mediapipe has the legacy solutions API; this project uses Tasks")
        from mediapipe.tasks.python import vision
        assert hasattr(vision, "HandLandmarker") and hasattr(vision, "PoseLandmarker")
        print(f"{OK}mediapipe Tasks API present")
        return True
    except Exception as exc:
        print(f"{BAD}mediapipe Tasks API unusable: {exc}")
        return False


def check_models() -> bool:
    ok = True
    for name in ("hand_landmarker.task", "pose_landmarker.task"):
        p = ROOT / "models" / name
        if p.exists() and p.stat().st_size > 1_000_000:
            print(f"{OK}{name} ({p.stat().st_size / 1e6:.1f} MB)")
        else:
            print(f"{BAD}{name} missing  <- run: python tools/download_models.py")
            ok = False
    return ok


def check_gl() -> bool:
    import moderngl
    for label, kwargs in (("headless (EGL)", dict(standalone=True, backend="egl")),
                          ("headless (default)", dict(standalone=True))):
        try:
            ctx = moderngl.create_context(**kwargs)
            r = ctx.info["GL_RENDERER"]
            v = ctx.info["GL_VERSION"]
            soft = any(s in r.lower() for s in ("llvmpipe", "softpipe", "swiftshader"))
            print(f"{WARN if soft else OK}{label}: {r} / {v}")
            if soft:
                print("          software rendering — fine for previews, too slow to project")
            return True
        except Exception:
            continue
    print(f"{WARN}no headless GL context (tools/preview.py will not work). "
          f"run.py may still work — it opens a real window.")
    return False


def check_window() -> bool:
    try:
        import glfw
        if not glfw.init():
            print(f"{WARN}GLFW cannot open a display here (headless or no X/Wayland session)")
            return False
        mons = glfw.get_monitors()
        print(f"{OK}GLFW ready, {len(mons)} monitor(s):")
        for i, m in enumerate(mons):
            mode = glfw.get_video_mode(m)
            name = glfw.get_monitor_name(m)
            name = name.decode() if isinstance(name, bytes) else name
            print(f"          [{i}] {name}  {mode.size.width}x{mode.size.height}"
                  f" @{mode.refresh_rate}Hz")
        glfw.terminate()
        return True
    except Exception as exc:
        print(f"{WARN}GLFW check failed: {exc}")
        return False


def list_cameras(limit: int = 8) -> None:
    import cv2
    print("\nprobing camera indices (a few seconds)...")
    found = 0
    for i in range(limit):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                print(f"{OK}index {i}: {frame.shape[1]}x{frame.shape[0]}")
                found += 1
        cap.release()
    if not found:
        print(f"{BAD}no cameras found")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-cameras", action="store_true")
    args = ap.parse_args()

    print(f"python {platform.python_version()} on {platform.system()} {platform.machine()}\n")
    ok = check_imports()
    print()
    if ok:
        check_mediapipe_api()
        check_models()
        print()
        check_gl()
        check_window()
    if args.list_cameras:
        list_cameras()

    print("\nnext: python tools/preview.py --sheet     (no hardware needed)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
