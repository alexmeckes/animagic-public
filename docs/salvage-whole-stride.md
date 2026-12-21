# Salvage whole-stride solve

The complete Salvage stride was solved with video observations, forward knee
hinges, temporal smoothness, foot contacts and deformation penalties together.
The guarded result is a **review candidate, not an accepted replacement**.
It reduces deformation and sole tilt but loses knee articulation and some
source-tracking fidelity. This is a meaningful tradeoff, not a solved run.

## Fixed inputs and method

The existing `skin_refined` rig and weights remain unchanged. Motion starts from
`final_repair_smooth`, using its 1.1667-second stride corresponding to source
video frames 114–141. The prior arm/balance repairs remain in the input. No
manually authored-run motion, new mesh, video or tracking request was used.

The inspected Salvage profile has three-axis hip/ankle controls and forward
X-axis knee flexion in 0–90 degrees, with sideways calf rotation removed.
Three temporal harmonics define the complete cycle, avoiding independent gap
patches. The solve uses trusted source observations, normalized separately for
each leg; fixed inferred stance centers and a 0.744-model-unit/s moving belt;
sole placement and orientation; floor clearance; limb edge deformation; and
acceleration. Body rotations stay fixed, while bounded root height/lateral
translation may adjust. This profile is character-specific, not inferred
universal anatomy.

The first 360-iteration candidate improved slip and tracking but worsened the
right-leg peak strain and sole tilt. One 180-iteration warm-started correction
added direct support-height spread and worst-edge envelope penalties. No
thresholds in the external quality gate were changed.

After solving, a constant 0.002783-model-unit vertical offset grounds the entire
guarded cycle using dense samples. It is the same translation at every frame,
not a frame-dependent floor patch. The actual GLB is evaluated at 72 and 144 FPS.

## Actual-export comparison

| Measurement | Previous retained run | Guarded candidate |
| --- | ---: | ---: |
| Left whole-leg peak strain (%) | 61.52 | 51.56 |
| Right whole-leg peak strain (%) | 87.01 | 75.39 |
| Left maximum per-frame p95 strain (%) | 26.12 | 25.62 |
| Right maximum per-frame p95 strain (%) | 29.83 | 28.61 |
| Left stance sole spread (% rest diagonal) | 1.254 | 0.899 |
| Right stance sole spread (% rest diagonal) | 0.924 | 0.943 |
| Left travel-compensated stance slip (% diagonal/s) | 2.064 | 3.942 |
| Right travel-compensated stance slip (% diagonal/s) | 1.929 | 4.721 |
| Left trusted leg reprojection median (px) | 24.03 | 28.10 |
| Right trusted leg reprojection median (px) | 42.03 | 48.39 |
| Sampled acceleration at 72 FPS (% diagonal/s²) | 1471.51 | 1317.45 |

The candidate's contact diagnostics remain below the existing 5% slip and 1%
sole-spread limits for the fixed core stance intervals, although sliding is
worse than before. Those selected intervals do not replace the general inferred
contact gate. Overall reprojection improves from 28.51 to 24.68 pixels while
both leg-region medians worsen; a whole-body average must not conceal that loss.

Most importantly, the guard reduces knee flexion to about 1–17 degrees on the
left and 0.6–7.7 degrees on the right. The visible result is stiffer. This suggests
the fixed rig/skin and observation/contact targets are restricting useful knee
motion; it does not isolate skinning as the exclusive cause.

Floor clearance, loop seam, actual-export correspondence and roundtrip pass.
At 144 FPS, acceleration still measures 2301.27% diagonal/s², above the 2000%
limit. Both limb strain gates still fail. Upper-body rotation matrices agree
with the input within 7.8e-16. The exported skin still has small cross-region
influences, so fixed body rotations do not certify unchanged body deformation.

## Deliverable and decision

Retained review directory:
`experiments/out/salvage_run_pilot/whole_stride_guarded/grounded/`.

- `Salvage_Stride_Candidate.glb`, `run.bvh`, `solve.npz`: candidate motion.
- `review/comparison.mp4`: previous run above left, new front above right, new
  source side and opposite side below, repeated without a closure-frame hold.
- `review/contact_sheet.png`: eight phase samples inspected from all three views.
- `quality/report.json`, `subframe_quality.json`, `result.json`, `manifest.json`:
  actual-export evidence, fixed-input hashes, tradeoffs and remaining failures.
- Parent `controls.npz`: editable numerical whole-stride parameters.

The original Salvage asset, fixed rig/skin, source tracks and previous retained
animation are unchanged. No game integration or production default was changed.
Scripts compile, actual GLB exports/reimports execute, and the final video decodes
without errors. This experiment adds no new shared production solver code.

The next useful character test is to isolate the remaining knee/boot deformation
under the same motion while correcting the rig's bend behavior. Do not keep
reducing joint motion solely to improve a strain score.

```sh
.venv/bin/python -m experiments.solve_salvage_stride
.venv/bin/python -m experiments.solve_salvage_stride --out experiments/out/salvage_run_pilot/whole_stride_guarded --warm-start experiments/out/salvage_run_pilot/whole_stride/controls.npz --iterations 180 --support-guard
.venv/bin/python -m experiments.evaluate_salvage_stride --raw experiments/out/salvage_run_pilot/whole_stride_guarded
.venv/bin/python -m experiments.render_salvage_stride experiments/out/salvage_run_pilot/whole_stride_guarded/grounded
```
