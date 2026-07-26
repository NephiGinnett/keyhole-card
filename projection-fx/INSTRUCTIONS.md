# What to do, in order

Written for the situation you described: no camera yet, and not much time for a
week or two. Everything in Part 0 works tonight on your laptop with no hardware
at all. Everything after that is ordered so each step is testable on its own,
and so a step never depends on something you have not yet confirmed works.

Rough time cost is marked on each part. Nothing needs to be done in one sitting.

---

## Part 0 — Tonight, no hardware (~20 minutes)

The whole visual system runs against a synthetic performer. You can see all four
effects, change every parameter and form an opinion about the look before you
spend anything.

```bash
cd projection-fx
pip install -r requirements.txt
python tools/download_models.py     # ~17 MB, one time
python tools/check_env.py           # should be all "ok"
```

Then:

```bash
python tools/selftest.py            # 16 checks, ~30 s, no display needed
python tools/preview.py --sheet     # writes captures/contact_sheet.png
python tools/preview.py --video captures/demo.mp4 --seconds 24
```

Open `captures/contact_sheet.png`. Twelve moments across a 24-second routine
that fires every effect: portal opening, arm through the ring, swipe cracks,
infection spreading.

If you have a display attached, this is the real thing, live, in a window:

```bash
python run.py --synthetic
```

**Then go edit `config.toml` and re-run the preview.** This is the actual point
of Part 0. Every effect is driven by numbers in that file, all commented. The
ones worth playing with first:

| Want | Change |
|---|---|
| Bigger, more dominant portals | `portal.size_scale` (2.2 → 4.0) |
| Cracks that linger vs. flash | `crack.decay` (0.988 → 0.997 or 0.96) |
| Different infection pattern | `virus.feed` / `virus.kill` — see the notes in the file |
| Less/more overall glitch | `glitch.block_amount`, `glitch.rgb_split` |
| Calmer, less busy frame | `ring.enabled = false` |

You do not need hardware for any of this, and decisions made here are decisions
you will not be making at 1 a.m. in a cold field.

---

## Part 1 — Buy the camera

See **[HARDWARE.md](HARDWARE.md)** for the full reasoning and a parts list.
The short version, if you want to just order something:

- A **monochrome global-shutter USB camera** with no IR-cut filter (OV9281-based
  modules are the standard choice and are sold for exactly this)
- A **940 nm IR illuminator** — 940 nm, not 850 nm, so nothing glows visibly
- A **940 nm IR pass filter** to fit the lens

That third item is the one people skip and regret. It makes the camera blind to
the projector's visible output, which is what stops the projected effects
landing on the performer from being read as bright blobs and wrecking tracking.

---

## Part 2 — Tracking, lights on (~30 minutes, the day it arrives)

Do not go into the dark room yet. Confirm the camera works at all.

```bash
python tools/check_env.py --list-cameras     # find its index
python tools/tracking_check.py --camera 1
```

No effects, no projector — just the camera image with the skeleton drawn on it
and the numbers that matter. Stand back about where the performer will be.

Targets:

| Reading | Want | If it's bad |
|---|---|---|
| hand rate | > 90% | move closer, more light, check focus |
| pose rate | > 90% | get your whole body in frame |
| track ms | < 40 | drop camera resolution in `config.toml` |

Press `M` to cycle to the segmentation mask view and confirm your silhouette is
being cut out cleanly. The virus effect and the body gate both depend on it.

---

## Part 3 — Tracking in the dark (~45 minutes)

Lights off, IR illuminator on, pointed at the performer — not at the camera, and
not at the projection surface.

```bash
python tools/tracking_check.py --camera 1
```

The image will look flat and grey. That is expected and is what `ir_boost` is
for. Live keys:

- `I` — toggle the IR contrast boost. You should see the hit rate jump with it on.
- `,` / `.` — gamma
- `;` / `'` — CLAHE strength
- `R` — reset the rate counters after each change

Work the numbers until hand rate is back above 90%, then **write the values you
settled on into `config.toml`** under `[camera]`. This is the single most
important tuning session in the whole project; everything downstream assumes
tracking works.

If you cannot get above ~70% no matter what: the illuminator is probably too
weak or too narrow. Add a second one, or move it closer and off to one side —
flat frontal IR gives poor shape definition.

### Before you tear the rig down, record footage

```bash
python tools/record.py takes/session1.mp4 --seconds 180
```

Three minutes of the movement you actually want: the finger spread, the reach
through where the ring will be, hard swipes, a hand landing on the chest. Then
every tuning session after this one can run against the file:

```bash
python run.py --video takes/session1.mp4
```

That is how you keep making progress on days you have twenty minutes and no
room set up. Given your next couple of weeks, do not skip this.

---

## Part 4 — First projection (~30 minutes)

Projector onto a wall, performer in front of it, camera seeing the performer.
Rear/wall projection first — it is much easier to align than body projection,
and it is the same software.

```bash
python run.py --camera 1 --fullscreen --monitor 1
```

If it opens on the wrong screen, press `TAB`. If the projector is not detected
as a second display, fix that in your OS display settings first — it must be
**extended**, not mirrored.

Start with one effect. Press `2`, `3`, `4` to turn off ring, crack and virus,
leaving just the portal. Spread thumb and index and confirm a static tear opens
between them, roughly where your hand is.

It will not line up exactly. That is Part 5.

Live keys, all listed on stdout at startup:

```
1 portal   2 ring   3 crack   4 virus   G body-gate   B glitch
R reset feedback   [ / ] crack threshold   - / = portal size
F fullscreen   TAB next monitor   S screenshot   C calibrate   ESC quit
```

---

## Part 5 — Calibration (~15 minutes, do it once per rig setup)

The camera and the projector do not share an optical axis, so what the camera
sees at a point is not where the projector paints it. Uncorrected, effects sit
next to the performer instead of on them, and the error grows as they move.

Press `C`. Four crosses appear; one pulses.

1. Stand where the performer will be.
2. Put your **index fingertip** on the pulsing cross — physically, in the
   projected light.
3. Hold still, press `SPACE`.
4. Repeat for all four. `BACKSPACE` redoes the last one.

It saves `calibration.json` and prints a reprojection error. **Under 0.02 is
good.** Higher than that means a fingertip was not really on a cross, or the
camera moved — redo it.

Redo calibration whenever the camera or projector moves, even slightly.

> A homography corrects for a flat plane. It cannot correct for the performer
> walking a long way toward or away from the camera — that is parallax, and it
> needs real depth data. In practice: pick a working distance, mark it on the
> floor, and stay near it. This is the strongest argument for the Kinect route
> in the original brief, and it is covered in HARDWARE.md.

---

## Part 6 — Tune the triggers (~45 minutes, with a person moving)

Now turn the effects back on one at a time and set thresholds against a real
body. Watch the diagnostic window while someone moves — it shows live speed in
hand spans per second next to the current threshold.

**Crack (press `3`).** Swipe hard. If cracks fire constantly during ordinary
movement, press `]` to raise the threshold. If you have to swing unnaturally
hard, press `[`. Ordinary dancing sits under 6; a deliberate swipe is 12–25.
Write the number you land on into `config.toml` as `crack.speed_trigger`.

**Ring (press `2`).** Reach an arm through the circle. A spark burst should fire
as you cross the boundary in either direction. Move the ring to suit the framing
with `ring.center_x` / `center_y` / `radius`.

**Virus (press `4`).** Put a hand flat on the chest and hold it. Infection
should start under the hand after about a third of a second and spread across
the silhouette. If it fires when a hand merely passes nearby, lower
`virus.contact_distance`. If it never fires, check the mask view in
`tracking_check.py` — no silhouette means no infection, by design.
`R` clears it. Set `virus.heal = 0.9995` if you want it to fade on its own.

**Portal (press `1`).** `-` / `=` adjust size live.

---

## Part 7 — Projection onto the body (~1 hour, the fiddly one)

This is the setup from the brief where the performer stands between projector
and camera and becomes the screen.

1. **Mount the camera as close to the projector's lens as physically possible.**
   Same height, same axis, ideally touching. Every centimetre of offset becomes
   misalignment that changes as the performer moves.
2. Recalibrate (Part 5) — with the performer standing at their mark, not with
   you standing at a wall.
3. Turn on the body gate: press `G`, or set `display.body_gate = true`.

The body gate masks output to the silhouette, so the projector only lights the
performer and the background stays properly black. Without it, you are lighting
the whole room and losing all the contrast you went into a dark room to get.
Soften the mask edge with `display.body_gate_feather` if the cutout looks harsh.

Expect to spend most of this hour on physical positioning rather than software.
Wear matte, light-coloured clothing — the body is now a projection surface and
black clothes absorb everything you throw at them.

---

## Part 8 — Outdoors

- Scout in **full darkness**, not at dusk. Moonlight costs more contrast than
  you expect.
- Power: a projector is 200–400 W. A 500 Wh portable station gives you a bit
  over an hour on a 250 W projector, less in the cold. Camera and laptop are
  noise by comparison. Bring more battery than you think.
- Dew on the lens after an hour is real. Bring a cloth.
- Everything in this project runs offline. No network needed once the models
  are downloaded.

---

## If something breaks

| Symptom | Cause | Fix |
|---|---|---|
| `module 'mediapipe' has no attribute 'solutions'` | You (or a tutorial) are using the old API. This project uses the Tasks API. | Nothing to fix here — that error means you're running some other code. |
| `missing model files` | Models not downloaded | `python tools/download_models.py` |
| `could not open camera index N` | Wrong index, or another app has it | `python tools/check_env.py --list-cameras` |
| Nothing tracks in the dark | Illuminator too weak, or aimed wrong | Part 3. Check with `M` that the raw image shows a lit body at all. |
| Effects lag behind the hand | Total latency | Lower camera resolution, use the `lite` pose model (see `tools/download_models.py`), turn on the projector's game/low-latency mode |
| Landmarks shiver when still | Filter too loose | Lower `tracking.smooth_min_cutoff` |
| Fast moves feel draggy | Filter too tight | Raise `tracking.smooth_min_cutoff` and `smooth_beta` |
| Effects land beside the performer | Not calibrated, or something moved | Part 5 |
| Cracks fire on their own | Threshold too low | Press `]`, or raise `crack.speed_trigger` |
| Whole frame washed out on body projection | Body gate off | Press `G` |
| Window opens on the laptop, not the projector | Wrong monitor | Press `TAB`, or `--monitor 1` |
| `GLFW could not start` | Headless machine, no display | Use `tools/preview.py` instead |

---

## A note on what got built

The brief offered two tracking routes and said to start with whichever hardware
was on hand. Since none was, this implements **Option B** — IR camera plus
MediaPipe — because it works with hardware you can still buy today, runs on any
laptop, and has no proprietary dependency. The Azure Kinect was discontinued in
2023 and its body tracking needs an NVIDIA GPU; that trade-off is laid out in
HARDWARE.md if you want to revisit it.

The brief also named TouchDesigner. This project renders its own effects instead,
so there is nothing to license and the whole thing is text you can diff. If you
would rather build visuals in TouchDesigner, the tracking layer will feed it —
set `osc.enabled = true` in `config.toml` and point an `OSC In CHOP` at port
7000. You get every landmark and every trigger as channels, and you keep the
smoothing and threshold logic, which is the genuinely fiddly part.
