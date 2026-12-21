# Salvage: skin repair with the fuller run held fixed

Latest follow-up: [cuff attachment and lining repair](salvage-cuff-repair.md).
The selected visual candidate is now `binding_repair/cuff_lined/`; its remaining
strain/contact failures are recorded separately from the closed cuff openings.

The current experiment isolates skin binding from motion reconstruction. It uses
the Salvage deckhand and the fuller whole-stride solve, without shortening its
stride or substituting the manually authored animation. The candidate remains
**needs review**, not deformation-ready or integrated into Salvage.

## Diagnosis

An edge classified by the original right-thigh skin region was actually on the
upper back. Vertex 4405 carried about 28.7% right-thigh influence while neighboring
vertex 4409 had none. Knee/hip motion therefore pulled part of the torso. The
original right-leg region's 92% peak strain partly measured this bad attachment,
not merely a difficult knee pose. Dominant skin regions are diagnostic proxies;
they cannot establish anatomical identity.

The remaining highest edges in the new actual export are the left boot/cuff
transition (7744–7783, frame 15) and right outer hip (444–446, frame 57). This does
not establish topology as the sole cause. Further work should isolate their
bindings and pivots with controlled poses before another full motion solve.

## Repair and controls

1. Inpaint torso support from connected neighbors with reliable non-leg weights,
   then smoothly remove thigh influence above the hips. Only coincident vertices
   with matching original bind weights share a solve variable.
2. Fit one static four-influence weight table around the pelvis and legs using
   28 samples of the unchanged run. Keep the original weights at rest z <= 0.11
   fixed to preserve the geometric boot region. Fit adjacent transitions while
   respecting this boundary.
3. Export the same BVH byte for byte. Check the actual GLB at 72 FPS and at 144 FPS,
   render fixed front and both side views, and compare independent knee bends.

No skeleton, rest geometry, normals, indices, UVs, materials or embedded texture
bytes changed. The source character and previous retained animation were not
overwritten. Mesh payload preservation and normalized four-weight skinning are
verified in `boots_preserved/export_result.json`.

The five pose probes are neutral plus independent 45° and 65° bends on each knee,
with compensating hip and ankle rotations. They are not training frames and are
not interpreted as a contact/timing clip. They were inspected during development,
so they are development probes, not an untouched final generalization test set.

## Results

Values are absolute edge-length strain percentages, measured in regions frozen
on the original rig, including any original anatomically incorrect attachments.
They are not percentages of damaged vertices or a visual quality score.

| Measurement | Previous bindings | Boots-preserved candidate |
| --- | ---: | ---: |
| Run: left-leg peak | 55.40 | 42.82 |
| Run: right-leg peak | 92.02 | 67.47 |
| Run: left-leg worst-frame p95 | 22.65 | 22.95 |
| Run: right-leg worst-frame p95 | 26.96 | 24.51 |
| Knee probes: left-leg peak | 64.74 | 60.55 |
| Knee probes: right-leg peak | 142.28 | 95.21 |
| Knee probes: left-leg worst-frame p95 | 27.88 | 30.19 |
| Knee probes: right-leg worst-frame p95 | 26.43 | 30.35 |

The isolated knee probes' upper-arm-region strain falls from 21.82%/17.19% to
below 0.004%, consistent with removing leg-driven upper-body contamination.
The exported run reproduces the fitted run's peak strain to rounding precision.
Broader strain on the deeper bends regresses despite improved peaks. This is a
partial repair, not a universal skinning fix or a passed animation suite.

## Rejected variants

- Removing stray leg weights and redistributing only to each vertex's existing
  torso weights produced new hip seams. Connected-surface inpainting was better.
- The first fitted candidate allowed boot-cuff weights to change below z=0.11.
  Peak strain inside that geometric region rose from 28.50%/36.92% to
  42.37%/42.11%. Keep this as a regression record, not the preferred candidate.
- A height-only rigid-foot postprocess in `boot_supported/` caused leg peaks of
  226%/278%. It was rejected before export. A spatial cutoff alone does not prove
  that every selected vertex belongs rigidly to one foot.

The first pass's preferred experiment is `binding_repair/boots_preserved/`. The parent
directory contains the earlier, regressing candidate. Neither is a production
default. The current export and dense-sampling failures are recorded in
`boots_preserved/review_result.json`; contact, deformation and acceleration
failures must not be hidden by a better peak-strain metric.

## Reproduction

Run from the animagic repository, using the existing saved Salvage inputs:

```sh
.venv/bin/python -m experiments.repair_salvage_bindings
.venv/bin/python -m experiments.fit_salvage_bindings --out experiments/out/salvage_run_pilot/binding_repair/boots_preserved
.venv/bin/python -m experiments.export_salvage_binding_repair --out experiments/out/salvage_run_pilot/binding_repair/boots_preserved
.venv/bin/python -m experiments.review_salvage_bindings
```

No generated video, remote tracker, provider API or paid GPU job is needed.
These scripts use this character's coordinates and bone names and are explicitly
experimental. Only the diagnostic process generalizes at this point.

## Follow-up: full hip surface and multiple calibration poses

The latest candidate is `binding_repair/full_hip_multipose/`. The previous
optimizer's abs(x) < 0.19 restriction excluded both vertices of the worst
outer-hip edge. This was an implementation boundary problem. The follow-up
includes the full hip circumference between z=0.11 and z=0.43 and retains the
same boot weights, skeleton and fuller run motion.

The fit uses 28 run samples plus eight explicit calibration poses: separate
left/right moderate flexion, deeper flexion, hip extension and ankle rotation.
Its objective now penalizes distributed strain and per-edge regressions as well
as the maximum. Five additional pose configurations were defined before the fit
and evaluated afterward: neutral, bilateral deep flexion, left/right strides
with lateral hip rotation, and bilateral bent knees. These are kinematic probes,
not physically grounded crouch animations. No challenge pose entered the loss.

| Measurement | Previous pass | Full hip / multiple poses |
| --- | ---: | ---: |
| Run left / right peak strain | 42.82 / 67.47 | 39.56 / 39.17 |
| Run left / right worst-frame p95 | 22.95 / 24.51 | 22.38 / 23.58 |
| Development knees left / right peak | 60.55 / 95.21 | 43.56 / 47.92 |
| Development knees left / right p95 | 30.19 / 30.35 | 23.15 / 24.02 |
| New challenge poses left / right peak | 67.03 / 100.46 | 52.43 / 54.88 |
| New challenge poses left / right p95 | 34.44 / 33.82 | 24.97 / 26.06 |

Actual export checks reproduce the run measurements. On the specific original
outer-hip edge, peak strain falls from 67.47% to 3.80%; on the original left
boot/cuff edge, it falls from 42.82% to 39.53%. Inside the fixed geometric boot
regions, strain remains 28.50%/36.92%. Surface payload, embedded texture and BVH
bytes are preserved. The original Salvage source hash remains unchanged.

Front and both side run renders, plus front/side development and challenge pose
sheets, were inspected. The thigh/pelvis silhouette changes are modest at the
review scale; the cuff still looks pinched in flexion. This is a better candidate
for continued work, not a completed repair. Self-intersection and volume
preservation remain unmeasured. Contact slip and leg strain gates still fail;
dense 144 FPS acceleration remains 2322.30% diagonal/s² against a 2000 threshold.
The original asset and production defaults are untouched.

The next binding investigation should isolate the cuff's mixed waist/calf/foot
support, maintaining the sole motion while testing changes above it. The current
frozen boot policy was useful for avoiding regressions, but cannot fix defects
inside that frozen region. Contact and interpolation require separate motion
work after the static skin comparison.

```sh
.venv/bin/python -m experiments.refine_salvage_bindings
.venv/bin/python -m experiments.export_salvage_binding_repair --out experiments/out/salvage_run_pilot/binding_repair/full_hip_multipose --source experiments/out/salvage_run_pilot/binding_repair/boots_preserved
.venv/bin/python -m experiments.review_salvage_bindings --out experiments/out/salvage_run_pilot/binding_repair/full_hip_multipose --baseline experiments/out/salvage_run_pilot/binding_repair/boots_preserved --source experiments/out/salvage_run_pilot/binding_repair/boots_preserved
```

The actual exported character is also saved as `character_review.blend` for
editable inspection. The GLB remains the tested animation artifact. There was one
fit in this follow-up, with no provider calls or challenge-driven refitting.
