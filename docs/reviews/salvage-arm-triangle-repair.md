# Salvage arm triangle repair: preservation passes, recovery rejected

The new policy preserves the known clear arm motion exactly, but its corrective
contact method fails from an incorrect start. The actual-intersection gate rejects
every recovery checkpoint, preventing a worse result from replacing the baseline.
Do not apply this correction method to the saved walk or promote solver defaults.

## Intent and inputs

This is a local contact-recovery experiment supporting the active Salvage walk.
It reuses the same SkinTokens rig, accepted crotch weight patch, exact synthetic
source, known camera and 64-key arm trajectory from the
[known-motion control](salvage-arm-contact-control.md). The body is fixed at rest.
No new GPU, fal, video generation, skinning or rigging ran. It is not a new walk.

The existing four arm parameters, 17 spline controls, bounds and 12.8 FPS timing
are unchanged. The near hand is visible in 64/64 frames and the far hand in 0/64.
Sixteen near observations remain excluded from fitting. Far image error stays
unavailable; known far 3D error is evaluation evidence, not an observed target.
Truth parameters initialize only the declared correct-start control. They are
never supplied as motion targets to the perturbed recovery.

## Bounded change

[Protocol](../../experiments/out/salvage_arm_triangle_repair/protocol.json): two
500-step CPU float64 Adam fits at .02, using the existing correct and incorrect
initializations. No sweep or additional fit was performed.

The change is a bundle, not a single-component ablation:

- Replace fixed relaxed-arm, opposition, elbow and yaw preferences with small
  penalties for pose change and acceleration of the change from initialization.
- Obtain actual intersecting arm/body triangle pairs from a persistent Blender
  BVH oracle. Include all three arm vertices in each pair's corrective constraint,
  including mixed upper-arm/forearm boundary weights.
- Penalize vertices behind the intersecting body's outward facet plane, with a
  .003 rig-unit margin. Retain encountered pairs and refresh posed normals every
  20 steps. Subframe pairs map to the nearest key for approximate gradients.
- At step 0 and every 20 steps through 500, check actual mesh intersections at
  253 local-SLERP/FK samples. Only checkpoints with zero crossings in **both**
  upper-arm and forearm/hand regions, and no lost observed hand, are eligible.
  Rank eligible checkpoints using fitting observations and minimum change only.
  Held-out source coordinates and known 3D errors never choose a checkpoint.

The original arm/body regions and coincident-vertex adjacency exclusions remain
fixed. An intersection gate is distinct from a geometric correction direction.
The facet-plane penalty is a surrogate, not the acceptance test.

A read-only preflight showed why simply extending the old nearest-facet penalty
was unsafe: at key 0 of the known clear motion it reports 129 negative distances
among nonattached vertices of complete arm regions, including two vertices in
complete forearm/hand faces. The new trial therefore activates corrections from
actual crossing pairs. This avoids penalizing an already clear initialization,
but does not make its subsequent correction planes valid.

## Results

[Metrics](../../experiments/out/salvage_arm_triangle_repair/metrics.json),
[full sampled triangle audit](../../experiments/out/salvage_arm_triangle_repair/triangle-audit.json):

| Variant | Excluded near image error | Near / far mean arm rotation error | Near / far distal crossing times, of 253 |
| --- | ---: | ---: | ---: |
| Known truth | 0 px | 0° / 0° | 0 / 0 |
| Incorrect initializer | 52.03 px | 15.83° / 14.05° | 85 / 253 |
| Previous fitter, correct start | 1.82 px | 12.34° / 15.22° | 106 / 0 |
| Previous fitter, incorrect start | 2.79 px | 10.16° / 10.11° | 50 / 0 |
| Triangle repair, correct start | **0 px** | **0° / 0°** | **0 / 0** |
| Triangle repair, incorrect start, rejected final | **37.21 px** | **23.37° / 33.10°** | **253 / 126** |

The correct-start trial stays exactly unchanged at every recorded checkpoint;
all 26 are eligible. Selection retains step 0, tied at zero fitting/change score.
Dense joint positions and rotations match truth within 1e-12. Upper-arm and
forearm/hand crossing counts are all zero.

The perturbed trial has **zero eligible checkpoints out of 26**. Its raw final is
saved as `perturbed_rejected.npz` solely for evaluation and explicitly rejected
visualization; there is no accepted `perturbed_start.npz`. Near elbow/wrist RMS
error grows to 4.27% of rig diagonal and far error to 7.93%. Near upper-arm
crossings occur at 253/253 times and far at 180/253. Near-hand visibility is
retained, but neither source fidelity nor 3D recovery passes.

The hard gate therefore works on these cases. The corrective objective does not.
This is not a successful reconstruction and is not a reason to rerun the GPU flow.

## Why the correction fails

[Read-only plane diagnosis](../../experiments/out/salvage_arm_triangle_repair/plane-diagnosis.json)
evaluates the initial bad pose's crossing-pair constraints at the **known clear
truth**, using the truth's posed body facets. Among 1,858 forearm/hand pair
constraints, **310 reject that clear truth**. Among 759 upper-arm pair constraints,
**181 reject it**. The worst signed plane discrepancy is approximately −.050 rig
units, even though the known finite triangles have no audited intersections.

A body triangle is finite. Extending its plane indefinitely and requiring every
arm-triangle vertex to stay outside that entire plane is stronger than requiring
the two finite triangles not to intersect. On curved geometry, this rejects valid
placements and creates conflicting pushes. Retaining encountered pairs can also
keep these constraints active after their local overlap has disappeared. This
proves a surrogate mismatch; the bundled trial does not isolate how much each
loss term, retained pair or subframe approximation contributes to the regression.

The next contact-method test should derive local separation from the actual
finite intersecting features, release inactive contacts, and verify that its
constraints admit the known clear motion before fitting. Keep the current exact
intersection gate and minimum-change control. Do not respond by increasing the
plane penalty weight or by introducing stronger preferred arm poses.

The monocular depth limitation remains separate: even a correct contact method
cannot infer the completely hidden arm from these observations alone.

## Validation and review

[Subframe checks](../../experiments/out/salvage_arm_triangle_repair/subframe-validation.json)
verify exact head/boot preservation and fixed bone lengths at 253 times. Mesh edge
stretch/compression is recorded separately; no skin repair was made. A separate
saved-motion Blender audit reproduces the oracle's selected/rejected status.
Crossing checks cover the declared arm/body regions and sampled times, not all
scene collisions, enclosed-volume overlaps or continuous-time safety.

Both new outputs are rendered in both original cameras at all 64 keys. The
comparison reuses byte-identical baseline renders. The alternate-view presentation
uses the same fixed crop/zoom in each panel; fitting coordinates do not change.
Normal and slow review media are decoded completely at 12.8/6.4 FPS. Exact evidence
and code hashes are listed in
[review hashes](../../experiments/out/salvage_arm_triangle_repair/review-hashes.json).

Codex reviewed the two-view phase sheets and a late recovery frame on 2026-09-13.
The correct-start repair matches the known pose. The rejected recovery visibly
misplaces both arms and does not preserve the intended swing. This is sampled
visual inspection plus full video decoding, not live engine playback. No user
acceptance is inferred.

- [Recovery comparison: right-hand trial is rejected](../../experiments/out/salvage_arm_triangle_repair/recovery.mp4)
- [Source camera](../../experiments/out/salvage_arm_triangle_repair/source-view.mp4)
- [Correct-start preservation](../../experiments/out/salvage_arm_triangle_repair/preservation.mp4)

| Stage | Decision | Evidence and reason |
| --- | --- | --- |
| Intent/rig/source preflight | accepted for this diagnostic only | Frozen character/control; known camera/labels; hidden far hand explicit |
| Correct-start preservation | accepted for this control | Exact motion retained; zero sampled crossings |
| Recovery skeleton/contact | rejected | No feasible checkpoint; source and 3D regressions |
| Deformation / challenge poses | not checked for acceptance | Edge metrics retained; no independent skin qualification |
| Loop / ending | not checked | Finite calibration clip |
| Export / engine | not checked | Diagnostic renders only, no accepted animation export |

Reviewer: Codex, 2026-09-13. Final `summary.status` is `rejected`, `export` is
`false`. The experiment is complete; the saved walk remains unchanged and is not
rerun because this recovery method failed its control. No solver default was promoted.

## Reproduction

Use a new output directory; the protocol guard refuses to overwrite completed trials:

```sh
.venv/bin/python experiments/salvage_arm_triangle_repair.py
.venv/bin/python -m experiments.evaluate_salvage_arm_triangle_repair
/Applications/Blender.app/Contents/MacOS/Blender -b --python experiments/check_salvage_arm_triangle_repair.py
.venv/bin/python -m experiments.diagnose_salvage_arm_triangle_planes
/Applications/Blender.app/Contents/MacOS/Blender -b --python experiments/render_salvage_arm_triangle_repair.py
.venv/bin/python experiments/review_salvage_arm_triangle_repair.py
.venv/bin/python -m experiments.finalize_salvage_arm_triangle_repair
```
