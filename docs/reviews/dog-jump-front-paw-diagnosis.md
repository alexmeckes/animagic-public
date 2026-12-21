# Dog jump: front-paw shape and orientation remain rejected

2026-09-16. The user reports that the front paws on the SkinTokens jump remain
janky. The original jump, rig, skin, dense motion and source are preserved. This
follow-up uses existing local data; no GPU or generation service ran.

## Evidence and two bounded tests

The crouch at source frame8 (1.333s) shows flat front paws. The dense original-mesh
transfer already tilts its paws upward, and the skeletal fit amplifies that curl.
Best rigid orientations of fixed distal surface patches give approximately
35.4/30.8 degrees upward on the dense left/right paws versus 74.7/82.0 degrees on
the rig. These are rest-relative YZ-plane descriptors, not calibrated video joint
angles. The camera views differ; the source flat-foot observation is visual.

The prior wrong-hind-leg influence repair is still present. Remaining front-paw
weights average about26–28% forearm influence. One frozen-motion skin test keeps
only existing ankle/toe influences belowZ.025, blending to the original binding
atZ.06. It reduces jump front-paw p95 log-strain by13.2%/11.0%, short of the
predeclared30% improvement. Jump center fidelity changes little; the earlier trot
has small center regressions of0.007/0.012 percentage points of height. Protected
vertices are exact. Seventy-three independent poses pass the declared numerical
transition allowance, with transition strain worsening. These probes were evaluated
numerically, not all visually reviewed. The weight-only trial is **not promoted**.

New evidence motivated one motion-only trial with the original unchanged skin.
It replaces distal dense fitting targets by best rigid paw patches, blends targets
out atZ.07, and gives distal samples20x weight. Only the eight front-leg joint
rotations are optimized; root, all other joint angles and the16,541 vertices with
no front-leg influence are exact. The optimizer remains3000 samples/220iterations;
there is no smoothing, ground constraint, new rig or hand-authored animation.

| Check | Original jump fit | Paw-orientation fit |
| --- | ---: | ---: |
| Left paw p95 orientation error to rigid dense patch | 68.81 degrees | 3.79 degrees |
| Right paw p95 orientation error | 78.54 degrees | 3.16 degrees |
| Left paw p95 center error / height | 3.00% | 0.59% |
| Right paw p95 center error / height | 3.74% | 0.88% |
| Left paw p95 edge log-strain | .1035 | .3166 |
| Right paw p95 edge log-strain | .0844 | .3778 |
| Whole surface p95 error / height | 5.36% | 5.16% |

This fixes much of the fitting-induced orientation error but makes local paw
shape worse. Joint excursions increase as the unconstrained solver compensates
for mixed forearm/wrist/toe skin influences. The motion-only candidate is
**rejected as a repair**, despite passing the old paw-center/range gates. Global
surface fidelity still fails. Comparative orientation/shape checks are diagnostic
post-fit checks, not a preregistered benchmark or acceptance waiver.

## Review and delivery

Codex inspected source frames8/12, dense and baseline skeletal frame8, and the
motion-test frames8/12 at full render size. The saved cropped comparison shows
source, dense reference, current rig and the rejected motion test at frame8.
Do not infer whole-clip, contact or engine acceptance from those visual checks.
All31 native timestamps of the diagnostic skeletal GLB reimport pass positional
parity (max1.73e-5units), with31bones, one skin and no morph targets. This verifies
serialization only. No experimental candidate replaces the original animation.

Artifacts under `experiments/out/dog_actionmesh_jump/`:

- `paw_support/`: failed weight-only test, earlier-trot check and73probe arrays.
- `paw_orientation/`: rejected motion-only fit, metrics, diagnostic GLB/Blend.
- `paw_orientation/paw-diagnosis.jpg`: visual explanation of the failure layers.
- `paw_orientation/review.json`: hash-bound decisions and limited review coverage.
- `paw-support-user-feedback.json`: exact user criticism tied to original GLB.

## Next bounded repair

First establish a front-paw binding that preserves its shape across independently
chosen wrist/toe flexion poses, including the newly exposed extremes. Then fit
front-leg motion with anatomical bend limits and explicit paw orientation/center
targets, measuring skin distortion as well as trajectory. Keep source orientation
agreement separate: matching the dense target alone cannot repair its initial
upward curl. Preserve the missing jump-height failure; the root was frozen here.
Do not repeat GPU recovery or promote these trial policies as defaults.

The [firmer-paw and bounded-fit follow-up](dog-bounded-paw-repair.md) reduces toe curl and paw
position error, but shifts deformation into the wrist transition. It remains a
separate diagnostic candidate; no defaults or original assets were replaced.
