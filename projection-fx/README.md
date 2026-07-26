# Interactive Projection Dance FX Rig

Real-time visual effects driven by hand and body movement, for dance shot in a
dark room or a secluded outdoor space. Infrared tracking, so the room can stay
dark and the projector keeps its contrast.

**This folder is self-contained and unrelated to the AR business card project in
the repository root.** Nothing here imports from there and nothing there imports
from here.

**→ [INSTRUCTIONS.md](INSTRUCTIONS.md) is the ordered list of what to do, and
Part 0 works tonight with no hardware.**
→ [HARDWARE.md](HARDWARE.md) covers what to buy and why.

---

## Try it with no camera

```bash
pip install -r requirements.txt
python tools/download_models.py
python tools/preview.py --sheet        # captures/contact_sheet.png
python run.py --synthetic              # live, if you have a display
```

A synthetic performer drives the whole pipeline through a 24-second routine that
fires every effect, so the look can be built and reviewed before any hardware
exists. It doubles as the regression test:

```bash
python tools/selftest.py               # 16 checks, no display needed
```

## The four effects

1. **Between-fingers static portal** — thumb and index spread apart and a
   ragged tear of RGB-split static opens between them.
2. **Arm through a portal** — a fixed static ring; crossing its boundary with a
   wrist throws a burst of sparks at the crossing point.
3. **Screen crack** — a fast swipe fractures the frame from the strike point,
   shards racing outward with branches, then slowly decaying.
4. **Virus spread** — a hand held against the body seeds a reaction-diffusion
   infection that spreads across the silhouette and nowhere else.

All four are additive over black, because a projector adds light: black in the
frame means no light, which is what keeps the room dark and the effects
emissive.

## How it fits together

```
camera ─► tracking thread ────► TrackFrame ──► SignalEngine ──► SceneState
(or a  )   MediaPipe Tasks      landmarks,     gestures,        portals, impacts,
(video )   + One Euro filter    pose, mask     thresholds       seeds, energy
(or the)                                                             │
(fake  )                                                             ▼
(dancer)                                                        Renderer
                                                            portal → crack →
                                                            virus → particles
                                                              → composite
                                                                     │
                                                                     ▼
                                                                 projector
```

| File | Does |
|---|---|
| `run.py` | live app, window, keys, calibration flow |
| `pfx/tracking.py` | MediaPipe Tasks wrapper, threaded so render never waits |
| `pfx/filters.py` | One Euro filter — the difference between smooth and amateur |
| `pfx/signals.py` | gestures → effect parameters. All interaction design is here. |
| `pfx/renderer.py` | the GPU pipeline, windowless by design |
| `pfx/shaders/` | GLSL for each effect |
| `pfx/calibrate.py` | camera→projector homography |
| `pfx/synthetic.py` | the fake performer |
| `config.toml` | every tunable, commented |

Two design decisions worth knowing before reading the code:

**Tracking runs on its own thread.** It costs 25–40 ms a frame. If the render
loop waited for it the projector would run at tracking rate and everything would
stutter. Instead the renderer draws at display rate against the most recent
tracking result.

**Gesture thresholds are measured in hand spans, not screen fractions.** The
same gesture produces completely different normalised distances depending on how
far the performer is standing from the camera, so any absolute threshold is only
correct at one spot on the floor. Dividing by the wrist-to-knuckle distance
makes a pinch a pinch anywhere in the room.

## Keys

```
1 portal   2 ring   3 crack   4 virus   G body-gate   B glitch
R reset feedback   [ / ] crack threshold   - / = portal size
F fullscreen   TAB next monitor   S screenshot   C calibrate   D diagnostics   ESC quit
```

## Tools

| Command | For |
|---|---|
| `tools/check_env.py` | is everything installed, what GPU, which cameras |
| `tools/tracking_check.py` | does tracking work in your dark room — run this first |
| `tools/record.py` | capture footage once, tune against it for weeks |
| `tools/preview.py` | headless renders: stills, contact sheets, mp4 |
| `tools/selftest.py` | assert every effect still fires |

## Using TouchDesigner instead

The original brief specified TouchDesigner. This renders its own effects so
there is nothing to license, but the tracking layer will happily drive TD: set
`osc.enabled = true` in `config.toml` and point an `OSC In CHOP` at port 7000.
Every landmark and every trigger arrives as channels, and you keep the smoothing
and threshold logic, which is the part that takes the longest to get right.

## Notes

MediaPipe 0.10.35 removed the legacy `mp.solutions.hands` / `mp.solutions.pose`
modules that nearly every tutorial online still uses. This project uses the
current Tasks API, which needs the `.task` model files — hence
`tools/download_models.py`.
