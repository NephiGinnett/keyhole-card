# Hardware

## The problem this solves

The room has to be dark for the projector to have any contrast, but a normal
webcam cannot see a dark room. Adding visible light to fix the camera destroys
the projection. The way out is to light the room in **infrared**, which the
camera sees and eyes do not.

There is a second, less obvious problem. In the body-projection setup the
projector is throwing bright moving images directly onto the performer — the
exact thing the camera is trying to track. A plain IR-sensitive camera still
sees visible light, so it sees your own effects painted on the body and tries to
track them. The fix is a filter that blocks visible light entirely.

## What to buy

| Item | Why | Rough cost |
|---|---|---|
| Mono global-shutter USB camera, no IR-cut filter (OV9281 module) | Monochrome sensors have no colour filter array, so they are markedly more IR-sensitive. Global shutter means fast limbs do not skew. These modules are sold specifically for IR tracking. | $30–70 |
| 940 nm IR illuminator (CCTV floodlight style) | Lights the performer invisibly | $15–40 |
| 940 nm IR pass filter, sized to the lens | Blocks the projected image from reaching the camera | $10–20 |
| Projector, 2500+ **ANSI** lumens | Contrast in a dark room | varies |

### Why 940 nm and not 850 nm

850 nm illuminators glow a dim but clearly visible red. In a dark room, on
camera, in a shot you are lighting deliberately, that glow will show. 940 nm is
genuinely invisible. The trade is roughly 30–50% less sensor sensitivity at
940 nm, so buy a slightly stronger illuminator than you think you need.

### On the projector

Ignore "LED lumens" or "peak lumens" in marketing copy — those numbers are
routinely inflated three to five times. Look for **ANSI lumens**, or a review
that measured it.

Two things matter beyond brightness:

- **Input lag.** Some projectors add 100 ms or more of processing. That is worse
  than everything else in this pipeline combined. Look for a game/low-latency
  mode.
- **Throw ratio.** In a small room a standard 1.5:1 projector has to be a long
  way back. Short-throw makes indoor work far easier.

### Mounting

For body projection, the camera should sit as close to the projector's lens axis
as you can physically manage. The mapping is a flat-plane correction; the closer
the two optical axes are, the less the mapping drifts as the performer moves
through the space. A small ball head clamped to the projector's own mount is
usually enough.

Point the IR illuminator at the performer from slightly off-axis. Dead-on
frontal IR flattens the body and gives the segmentation mask less to work with.

## The Kinect option

The original brief listed the Azure Kinect first, and depth sensing genuinely
does solve one thing this build cannot: parallax. With real depth, a performer
walking toward or away from the camera stays correctly mapped. With a
homography, they do not.

The reasons this project went the other way:

- **The Azure Kinect DK was discontinued in 2023.** New units are scarce and
  priced accordingly. The Orbbec Femto Bolt is the supported successor and uses
  the same depth module and SDK.
- **Azure Kinect body tracking wants an NVIDIA GPU.** The Body Tracking SDK is
  built on CUDA; without one you are on a slow fallback path.
- **Kinect v2 is cheap but awkward.** It needs a proprietary USB 3.0 adapter,
  and the official SDK with skeleton tracking is Windows-only. `libfreenect2`
  gives you depth and IR on other platforms but no official skeleton.

If you already have a Kinect, or you specifically need the depth, the code is
structured to accept it: `pfx/tracking.py` produces a `TrackFrame`, and
everything downstream consumes only that. A Kinect backend would fill in the
same fields — landmarks from the body tracking SDK, and a much better silhouette
mask from thresholded depth than MediaPipe's segmentation gives. Nothing in the
renderer or the effects would need to change.

## Minimum computer

Tracking is CPU-bound and runs about 25–40 ms per frame on a recent laptop CPU.
The effects are GPU-bound but light — any discrete GPU or recent integrated
graphics will hold 60 fps at 1080p. Integrated graphics from the last five years
is fine. What you cannot use is software rendering; `tools/check_env.py` warns
you if that is what you have.

## Latency, honestly

End to end you are looking at roughly:

```
camera exposure + transfer   15-35 ms   (60 fps camera halves this)
tracking                     25-40 ms   (lower resolution helps most)
effects render                5-10 ms
projector processing         16-100 ms  (game mode matters enormously)
```

So 60–180 ms, and the projector is the part you have least control over once
bought. It is very noticeable on a fast swipe and essentially invisible on a
slow reach. Choreograph accordingly, and treat the crack effect — which fires
*on* a fast movement and then plays out over a second — as the friendliest of
the four to latency.
