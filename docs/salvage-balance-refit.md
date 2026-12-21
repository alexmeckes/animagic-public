# Salvage run: pelvis, torso and leg balance trial

The retained candidate reduces the persistent sideways lean. It remains
**needs_review**, with unresolved skin deformation, ground contact and loop
failures. The original Salvage asset is unchanged. This was entirely local:
two bounded fits reused the saved video tracks and guided-arm solve.

## What changed

`experiments/refit_salvage_balance.py` adjusts lateral pelvis/spine rotations,
small leg rotations, and bounded lateral/vertical root translation together.
The torso target removes mean lateral bias and retains alternating sway within
a soft six-degree target. Forward lean has a preservation penalty. Root forward
translation, root rotation, head world rotation, and local arm articulation
remain unchanged to numerical precision.

The foot targets preserve the original in-place sole trajectories, lifting
penetrated target samples to ground. They do not lock the boots to stationary
world positions. Sole height supplies inferred support confidence for a weak
pelvis-within-foot-envelope constraint. This is not a physical center-of-mass
test or observed ground-truth contact reconstruction.

The first trial (`balance_refit/`) corrected the posture but increased leg
stretching. It was not retained. The second (`balance_refit_guarded/`) adds a
penalty for increased absolute edge strain across leg surfaces and attachments.
It allows a small tolerance and is a soft penalty, not a hard guarantee.

## Before and retained result

Roll is the world-space angle of the transformed rest-up vector, measured after
the first second. Surface and tracking metrics use the actual reimported GLB.

| Measurement | Guided-arm input | Retained balance refit |
| --- | ---: | ---: |
| Median torso roll | -7.80° | -1.47° |
| Maximum absolute torso roll | 16.78° | 8.57° |
| Median hip roll | -5.87° | -0.36° |
| Trusted body/leg reprojection median | 1.89 px | 3.39 px |
| All trusted tracks reprojection median | 2.61 px | 4.82 px |
| Worst ground penetration, mesh diagonal | 3.63% | 1.23% |
| Left whole-leg peak local edge strain | 167.56% | 162.85% |
| Right whole-leg peak local edge strain | 356.60% | 333.50% |

The result trades camera matching for a more upright straight-run pose. It does
not restore missing far-arm observations. Whole-leg strain peaks improve, but
individual edges can still worsen: maximum added absolute strain is 4.71 and
4.84 percentage points on left/right legs. The smaller inferred paw regions
have slightly higher peaks (left 140.34 → 141.15%, right 165.61 → 167.01%).
The quality system's added-edge-change gate also counts changed lengths that
reduce existing strain; it still fails and has not been bypassed.

The same-source inferred stance intervals show slightly lower lateral sole
speed on both sides. This is a relative check; it does not certify slip-free
motion. Forward slip still needs controller-space evaluation. Both sole-spread
peaks improve but remain over the existing limit. Elbow strain is effectively
unchanged, and the full take remains an unaccepted loop with an initial pose
transition and end-of-take acceleration failures.

## Review and evidence

Fixed-camera front and both-side views of the actual export show a more centered
torso while retaining the guided arm movement and recognizable run. The eight-
time contact sheet and a full-resolution six-second comparison frame were
inspected. This is a local export review, not Godot integration approval.

Evidence root: `experiments/out/salvage_run_pilot/balance_refit_guarded/`.

- `animated.glb`, `run.bvh`, `solve.npz`: retained diagnostic candidate.
- `review/comparison.mp4`: guided-arm input front versus corrected front,
  with corrected source and opposite sides below.
- `review/contact_sheet.png`, `review/frame_6s.png`: reviewed image evidence.
- `result.json`, `quality/report.json`: fitting and actual-export checks.
- `surface_comparison.json`: regional strain, clearance and preservation checks.
- `authoring.py`: exact local fitter snapshot for replay.

Validation: 88 tests pass. Export roundtrip, finite motion, mesh correspondence,
surface continuity and animation presence pass. Source bytes are unchanged.
Local arm rotations agree within 2.2e-15; root forward translation and head
world rotation are unchanged. Both distal arms pass the sampled convex-torso
clearance proxy, which is not continuous triangle intersection certification.

The [subsequent repair pass](salvage-run-repairs.md) now supplies improved static
skin weights, moving-belt contact correction and an accepted loop seam. It
remains `needs_review` for localized deformation and other reported limits.
Keep the upright/deformation tradeoff in the workflow: a better front-view pose
alone must not qualify a new animation. These fitting weights and semantic bone
names remain a Salvage experiment, not a validated general biped policy.
