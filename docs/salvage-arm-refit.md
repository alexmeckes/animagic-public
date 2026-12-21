# Salvage run: constrained arm trial

The retained local candidate is **needs_review**, not an approved suite clip.
It improves the wide T-pose into bent run arms, but stronger bends expose
elbow surface deformation. No new video, tracking or GPU work was performed.
The original Salvage asset is unchanged.

## Method

`experiments/refit_salvage_arms.py` reuses the saved run solve and observations.
It edits the Upperarm → ForearmRepair → HandRepair chains and their descendants;
all other bone transforms and the root trajectory remain frozen. Shoulder
abduction is bounded to 20–42 degrees in torso space, elbow flexion to 55–115
degrees. Opposite thigh motion supplies an arm-swing prior. A transported hinge
frame avoids the roll singularity of rebuilding the forearm frame against a
fixed forward vector. The first second blends into the constrained pose.

These are anatomical and gait priors, not additional recovered evidence.
The left arm has 59,450 trusted frame-point observations after filtering; the
right has zero. On that same left-arm subset, median reprojection error rises
from 5.38 pixels in the original pilot to 42.21 pixels in the retained candidate.
The visually improved pose therefore sacrifices exact source-video matching.

## Actual-export review

The exported GLB was reimported and rendered from front and both sides using
fixed cameras. All 6,815 vertices without arm influence are exactly unchanged
in the actual-export comparison. Distal-arm versus torso convex-hull checks
find no penetration after the first second; this is a sampled proxy check,
not continuous triangle-level intersection certification.

Local edge strain relative to rest exposes the remaining problem:

| Region | Original peak | Retained peak |
| --- | ---: | ---: |
| Left arm | 115.85% | 173.15% |
| Left hand | 54.81% | 6.63% |
| Right arm | 25.94% | 152.43% |
| Right hand | 0.0106% | 0.0109% |

These peaks describe individual edges, not whole-limb stretch. Hand deformation
improves, but elbow peaks worsen. Abrupt upperarm/forearm weight transitions
near the elbow are a plausible contributor; a localized skinning repair has
not yet been performed. Fixing hinge-frame roll did not eliminate that strain.
The original foot deformation and unaccepted loop remain unresolved.

## Evidence and continuation

Retained evidence root: `experiments/out/salvage_run_pilot/arm_refit_hinge/`.

- `animated.glb`, `run.bvh`, `solve.npz`: constrained motion candidate.
- `review/comparison.mp4`, `review/contact_sheet.png`: original front beside
  corrected front, source side and opposite side; full eight-second take.
- `result.json`, `quality/report.json`, `quality/glb_reimport.npz`: status,
  preservation checks and actual-export measurements.
- `surface_comparison.json`, `fidelity.json`: regional deformation and trusted
  observation error; source SHA-256 preservation check.

Earlier local trials remain in `arm_refit/`, `arm_refit_torso/` and
`arm_refit_gait/`. They are diagnostic history, not alternate approved exports.
The reusable frame math is in `animagic/arm_pose.py`; the fitting experiment is
not integrated into the production pipeline. The full test suite passes:
88 tests, including hinge orthonormality, continuity and finite gradients.

## Follow-up: persistent lateral lean

Front-view review also exposes a persistent sideways body lean. Measuring the
world-space roll of each bone's transformed rest-up vector after the first
second gives a median of -5.87 degrees at Hip and -7.80 degrees at Spine02;
Spine02 reaches -16.78 degrees and stays below -3 degrees for 76% of those
frames. These are bone orientation measurements, not a center-of-mass balance
test. The hip-to-head position line has a smaller median inclination (-1.19
degrees), so a head-center-only check would understate the torso tilt.

Root, Hip, Spine02 and Head rotations exactly match the original saved solve.
The arm-only trial preserved this issue. The fitting objective has no explicit
upright or gait-balance term; single-view depth ambiguity is a likely contributor,
not a proven exclusive cause. Uneven foot support has not been isolated yet.

The joint pelvis/torso/leg trial is now complete; see
[the balance-refit findings](salvage-balance-refit.md). Its retained guarded
candidate reduces median torso roll from -7.80 to -1.47 degrees with lower
ground penetration, while preserving the guided local arm articulation.
It remains `needs_review`: tracking accuracy decreases and skin/contact/loop
failures remain. Next, stress-test and repair local elbow/leg skinning and
resolve foot and loop failures. Keep the far-arm evidence limitation explicit.
Do not batch the suite until actual-export deformation and loop checks pass.
