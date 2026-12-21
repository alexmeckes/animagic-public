# Salvage: whole-body lateral posture repair

The user identified persistent sideways lean and requested a repair. One bounded
360-step refit replaces the upper-chest-only posture objective with core-bone
and actual skinned-centerline constraints. The reconstructed character is more
centered in inspected front-view poses. This is a posture improvement; the run
remains unapproved, and boot/cuff deformation still fails.

## Diagnosis and controlled change

The earlier “torso tilt below 0.6°” result measured only `Spine02` in its own
horizontal heading. Pelvis/lower-spine lean and upper-body counter-rotation could
hide behind that score. It did not establish upright whole-body posture.

The new experiment measures Hip, Waist, Spine01, Spine02 and Head in one shared
horizontal pelvis frame, with forward pitch reported separately. Fixed rest-space
pelvis/chest/head vertex regions also constrain the actual skinned centerline.
Exact linear-skinning centroid moments make this inexpensive during fitting;
independent evaluation uses the reimported GLB vertices. This adds no strain loss.

Soft lateral bounds are 4° for core axes and 3° for surface axes, with a penalty
on persistent signed bias. Forward pitch and relative twist guards prevent
compensations. These are experimental Salvage assumptions, not universal anatomy
or action defaults. Their bundled effect is tested; individual attribution has
not been established. This is not a dynamic balance solver.

The source frames (84–167 at 24 FPS), tracks, cameras, anatomical rig, repaired
skin and inferred running/contact schedule are unchanged. Schedule arrays and
frozen input hashes were checked. No generation, tracking or skin repair ran.

## Measured outcome

Signed median / maximum absolute lateral angle, degrees, using a common pelvis
heading for both candidates:

| Measure | Before | After |
| --- | --- | --- |
| Hip | -7.78 / 16.65 | -0.86 / 4.29 |
| Waist | -7.23 / 20.45 | +0.01 / 4.04 |
| Spine01 | -3.19 / 24.93 | -0.80 / 4.12 |
| Spine02 | +1.80 / 12.46 | -1.26 / 4.12 |
| Head | +2.14 / 16.75 | -0.49 / 4.04 |
| Mesh pelvis–chest | -3.82 / 16.80 | -0.38 / 3.04 |
| Mesh pelvis–head | +0.88 / 9.25 | +0.15 / 3.07 |

Six flight intervals remain. Central-cycle knee peaks are 76.70°/71.75° versus
78.29°/74.94°. Material-contact speed mismatch p95, as fraction of inferred belt
speed, changes from 9.94%/8.84% to 6.21%/9.18%. Held-out left thigh/calf projection
errors improve to 10.45/7.37 px, while right calf/foot worsen from 14.20/7.00 to
18.23/10.18 px. Hidden-arm and depth uncertainty remain; posture centering is an
imposed prior, not newly observed source truth.

Actual exported skin still has 79.54%/96.37% peak leg-region edge strain and
2.17% rest-diagonal floor penetration. The shared world-contact slip test does
not establish slip under this in-place belt model. Unspecified diagnostic
playback is deliberately unclosed. No seam, engine or subframe approval is claimed.

## Evidence and validation

- [Normal-speed before/after](../experiments/out/salvage_run_pilot/whole_body_mesh_preview/review/comparison.mp4),
  [half speed](../experiments/out/salvage_run_pilot/whole_body_mesh_preview/review/comparison_half_speed.mp4).
  Before is left, after right; front above, side below, identical cameras.
- [Independent posture measurements](../experiments/out/salvage_run_pilot/skeleton_whole_body/whole_body_posture.json),
  [provenance and review](../experiments/out/salvage_run_pilot/whole_body_mesh_preview/posture_fix_manifest.json),
  [mesh technical report](../experiments/out/salvage_run_pilot/whole_body_mesh_preview/quality/report.json).
- Ten focused posture/cadence/arm-frame tests passed, including exact centroid
  skinning, world-heading invariance, and detection of an upright chest hiding
  a tilted lower body. BVH joint roundtrip error is 0.00000227 model units; GLB
  vertex roundtrip error is 0.0000908% of rest diagonal. Both comparison videos
  decode successfully (84 native frames; 167 half-speed frames).
- Codex inspected before/after and front/side/opposite contact sheets. Those
  sampled poses support reduced lean and retained forward pitch. Continuous
  playback was not visually reviewed. Neither numeric results nor sheet review
  imply user acceptance. Previous rejected assets remain rejected.

## Reproduce

Run from the repository root:

```sh
.venv/bin/python -m experiments.recover_salvage_skeleton --out experiments/out/salvage_run_pilot/skeleton_whole_body --initial experiments/out/salvage_run_pilot/skeleton_running_contacts/motion.npz --anatomical --posture --running --material-contact --whole-body --fixed-schedule experiments/out/salvage_run_pilot/skeleton_running_contacts --steps 360
.venv/bin/python -m experiments.evaluate_salvage_skeleton experiments/out/salvage_run_pilot/skeleton_whole_body
.venv/bin/python -m experiments.preview_salvage_running_mesh --motion experiments/out/salvage_run_pilot/skeleton_whole_body --out experiments/out/salvage_run_pilot/whole_body_mesh_preview
.venv/bin/python -m experiments.evaluate_salvage_posture experiments/out/salvage_run_pilot/skeleton_whole_body experiments/out/salvage_run_pilot/skeleton_running_contacts --mesh experiments/out/salvage_run_pilot/whole_body_mesh_preview/quality/glb_reimport.npz --baseline-mesh experiments/out/salvage_run_pilot/running_mesh_preview/quality/glb_reimport.npz
.venv/bin/python -m experiments.compare_salvage_mesh_previews experiments/out/salvage_run_pilot/running_mesh_preview/review experiments/out/salvage_run_pilot/whole_body_mesh_preview/review
.venv/bin/python -m pytest tests/test_salvage_body_posture.py tests/test_running_motion_prior.py tests/test_salvage_arm_frame.py -q
```

Further work should isolate binding on frozen motions plus independent challenge
poses. This experiment does not promote any shared solver defaults.
