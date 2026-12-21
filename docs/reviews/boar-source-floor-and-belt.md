# Boar walk: source floor and in-place speed audit

2026-09-22. This audit uses the saved boar video, source-frame evidence, original
mesh, aligned ActionMesh recovery, dense transfer and first skeletal fit. It
does not regenerate or alter any of them. The reproducible numeric output is
[`source-floor-audit.json`](../../experiments/out/boar_walk/analysis/source-floor-audit.json),
produced by [`audit_boar_source_floor.py`](../../experiments/audit_boar_source_floor.py).

## Decision

Treat **z=0 as the original model's sole-height convention**, not as a ground
plane independently measured in the AI video. The reference image was rendered
with a Blender plane at z=-0.004, but the video generator received that image,
not the Blender scene, camera or plane geometry. The resulting video has a white
background and a soft moving shadow without a visible ground grid, horizon or
fiducial. The saved [`source-camera.json`](../../experiments/out/boar_walk/source-camera.json)
describes the reference render only. The prompt requests an in-place walk, but
the video supplies no measured treadmill/belt velocity.

The largest negative hoof heights are **already present in the aligned raw
ActionMesh reconstruction**. Dense transfer and skeletal fitting increase the
extreme. An opening-only 3D shape registration places raw frame 0 near z=0;
it does not calibrate the video floor. This evidence disfavors a *single static
coordinate offset* as the whole explanation, but cannot distinguish later
ActionMesh depth drift from inconsistent or ambiguous source-video contact.

## Evidence by stage

The original mesh is 0.5930 units tall. All four rest-hoof quadrants reach
z=0. The reference-render plane at -0.004 is recorded in
[`prepare_boar_asset.py`](../../experiments/prepare_boar_asset.py), while the
normalized mesh itself contains no plane. The video came from a single reference
image, according to [`video-request.json`](../../experiments/out/boar_walk/video-request.json).
Its [`source-review.json`](../../experiments/out/boar_walk/source-review.json)
labels exact contacts and far-side articulation unknown. The BRIA preparation
retained the character silhouette but removed background/shadow as motion input;
for example, the source frame 21 shadow pixel at (800, 975) has alpha zero in
[`input/0021.png`](../../experiments/out/boar_walk/input/0021.png). ActionMesh
therefore did not observe the reference ground or the video's shadow.

| Geometry, 31 frames at 6 fps | First-frame minimum z | Worst minimum z | Relative to body height |
| --- | ---: | ---: | ---: |
| Original rest mesh | 0 | — | — |
| Aligned raw ActionMesh | +0.00020 | -0.02201, frame 29 | -3.7% |
| Original-topology dense transfer | ~0 | -0.02948, frame 21 | -5.0% |
| First SkinTokens joint fit | ~0 | -0.03325, frame 21 | -5.6% |

These are vertex minima against the **declared model floor**, not calibrated
penetration against observed source ground. The ActionMesh alignment is one
similarity transform fitted to opening geometry (opening Chamfer p95 0.0242);
its rotation is nearly identity. No per-frame re-alignment creates these minima.
Fixed opening-region diagnostics locate the raw extremes at the near hind
(-0.0220) and far front (-0.0177). Dense transfer reaches -0.0276 and -0.0295
in those regions; the fit reaches -0.0248 and -0.0333. These region labels are
case-specific spatial masks, not tracked source hoof identities.

The source frames [0](../../experiments/out/boar_walk/source-frames/0000.png),
[21](../../experiments/out/boar_walk/source-frames/0021.png) and
[30](../../experiments/out/boar_walk/source-frames/0030.png) show recognizable
steps and shadow/sole proximity, but not a sharp contact boundary or reliable
far-side sole. Video pixels alone do not assign a world z to a dark hoof tip.
If the reference plane had been preserved exactly, its -0.004 offset is much
smaller than the later stagewise excursions; exact preservation was not tested.

The prior [local-contact trial](boar-contact-local-fit.md) estimated a backward
sole speed of 0.1899 model units/second from *fitted* low-phase hoof movement.
Its support intervals were hypotheses at 0.65–0.70 confidence near-side and
0.30–0.35 far-side, and belt-relative spans of the near-side proposed stances
reached roughly 0.10–0.12 units. Because speed and phases are derived partly
from the same recovered motion they would constrain, they are useful diagnostics
but cannot calibrate ground-relative no-slip motion. There is no rendered belt
texture or tracked stationary floor point.

## Prefit gate for this route

Before fitting bones, save four fields for each candidate: the **model floor
convention**, **source floor status** (calibrated/inferred/unknown, with evidence),
**root-motion convention** (in-place or translating), and **per-foot visible
support evidence with occlusion/confidence**. Compute minimum hoof z separately
for aligned raw recovery and original-topology dense transfer against the model
floor, using the same declared anatomical regions. Keep the joint fit as a third
comparison. This check localizes the first stage that conflicts with the chosen
floor; it does not by itself prove physical penetration.

For this case, the gate is **source-floor unknown; model-floor inferred;
in-place root; raw/dense floor conflict present**. Do not hard-lock hooves to
z=0 or promote an exact belt speed from the video. A bounded local contact fit
may still use a soft, explicitly inferred floor prior, but it must compare the
visible sole motion and whole-mesh fidelity to the frozen baseline. If a future
case's raw recovery is clear and only the dense transfer falls below its
declared floor, investigate transfer. If raw and dense clear it but the fit does
not, investigate rig fitting. Here the conflict begins upstream of both.

To *calibrate* source contact rather than infer it, we need independent scene
evidence: known ground geometry/camera mapping that remains stable through the
video, or an independently captured 3D/multi-view source with visible contacts.
For a video-only in-place gait, game travel speed can instead be selected at
runtime and validated against apparent stance drift; it should not be presented
as a velocity recovered from this source.
