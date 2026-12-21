# Known-motion rotation control

2026-09-18. **Completed: no severe tearing in the controls, but both turning
recoveries fail to reproduce heading.** Diagnostic follow-up to the rejected
[turning hop](dog-actionmesh-turn-hop.md). This test asks whether whole-body
turning, local articulation, or their combination causes recovery damage. It is
not a new production animation or a repair of the rejected hop.

## Frozen experimental design

Three 31-frame sequences at 6 fps share the original beagle mesh/materials,
opening pose, fixed orthographic camera, image conditioning, generated initial
ActionMesh mesh, seed 44, and prediction/decoding settings:

1. **Articulation:** a modest four-leg flex and return using the cached corrected
   SkinTokens binding. Exact vertices are saved; anatomical/contact realism is
   not the test. Existing binding limitations are part of the known input.
2. **Rotation:** the static original mesh rotates 150 degrees about the pelvis,
   following a smoothstep from 2.4 to 3.5 seconds. Mesh edge lengths stay constant.
3. **Combined:** exactly the first sequence transformed by the second sequence's
   rigid rotation. Its edge strain is numerically identical to articulation alone.

Known geometry, joint motion, camera and rotation schedules stay local. Inference
receives rendered RGBA pixels and settings only. Exact rendered alpha removes
segmentation uncertainty from this control; it therefore does not test BRIA or
AI-video identity consistency. Far-side occlusion remains.

Integer silhouette-centering preserves every nonzero-alpha pixel, followed by a
single crop shared across all three cases. Upstream image preprocessing is also
shared across all 93 images, preventing per-case framing/scale differences. All
three processed opening frames must be pixel-identical. The upstream initial
mesh/latent is generated once and copied into each independent motion inference.
This deliberately controls anchor variation rather than measuring end-to-end
variation across separate anchor predictions.

The budget is one initial-mesh generation, three Stage I predictions and three
stride-8 Stage II decodes. Stage I keeps stride 15. Decoder window predictions,
their anchor geometry and timestamps are saved before first-write assembly; no
window policy is changed, and no parameter sweep follows. All 93 masked input
frames were visually reviewed before dispatch. The TypeSafe skill was consulted;
geometry/control checks remain deterministic and no TypeSafe API call is needed.

An optional local oracle applies the exact known yaw to articulation-only
recovery and compares that composition with combined recovery. It needs no new
inference. This can test the value of separating global rotation, but it uses
ground-truth yaw and a separately rendered no-turn video; it is not an automatic
solution for the original AI video.

## Evaluation contract

Per-frame unique-edge strain and best rigid-fit residual measure whether recovery
preserves shape. The turn-only input makes nonrigid damage particularly clear.
Ground-truth articulation strain is reported alongside recovery strain rather
than assuming all input deformations are rigid.

One similarity registration aligns the shared recovered opening mesh with known
opening geometry. No later rotational/scale registration corrects the recovered
surface-distance scores. Per-frame translation is removed because inputs were
silhouette-centered. Opening shape mismatch, approximate torso rotation error,
surface distance, rigid residual and deformation tails are reported separately.
The rotation/similarity measurement is checked against an independent exact
rotation, translation and scale. Approximate initial correspondence and inferred
back-side shape limit absolute geometric accuracy.

Every retained frame is checked against its owning decoder window. Overlapping
predictions show whether damage is already present within a window. All controls
share the same window schedule, so timing coincidence alone cannot establish
that a handoff caused a failure; shifting action timing would be a separate test.

Case artifacts live in `experiments/out/dog_actionmesh_rotation_control/`.
The protocol, exact truth, input hashes, camera, input review and inverse pixel
maps are retained. No motion, skin, engine or user acceptance is implied by dispatch.

## Results

One anchor generation, three motion predictions and three decodes completed in
one GPU session. All manifest files were retrieved and hash-verified. The pod
ended EXITED after 1,354 seconds; worker setup/preprocessing took 506 seconds,
and the three cases took 270, 254 and 254 seconds. No inference retries ran.

| Case | Maximum frame fraction of edges stretched over 2x | Expected ending rotation | Recovered ending rotation magnitude |
| --- | ---: | ---: | ---: |
| Limb flex only | 0.215% | 0° | 0.40° |
| Rigid turn only | 0.029% | 150° | 1.32° |
| Flex plus turn | 0.068% | 150° | 1.57° |

Rotation magnitude is the angle of the best proper rigid fit between recovered
opening and ending vertex correspondences, not separately estimated yaw. Torso
orientation errors against truth are approximately 151 degrees in both turning
cases. The expected turn is present in the saved processed model inputs. Remote
scheduler, guidance and image-encoder code was inspected: context is recomputed
per input and the denoising schedule initialized per call. All recovered anchors
are identical.

All 31 poses in all three cases were inspected from two opposing views. None
shows the crossing ribbons seen in the AI hop. Small surface drift, changed tail
shape and paw motion errors remain. A post-review paw diagnostic finds front-paw
peak motion amplitudes near truth (0.99–1.01x in the no-turn case), while hind-paw
peak excursions are 2.03–2.44x. At the intended flex peak those hind errors are
smaller; the amplitude statistic also captures later drift. Approximate opening
nearest-neighbor paw labels and torso-relative motion are used; this is not
contact or anatomical certification.

Window predictions were saved before assembly. First-write ownership reproduces
every retained frame exactly. Maximum overlapping-window p95 vertex disagreement
is 0.50%, 0.80% and 0.53% of body height respectively. No hidden decoder window
contains the severe original tearing. The unchanged schedule does not establish
a causal handoff explanation for the AI hop.

**The initial hypothesis was not reproduced.** A large turn alone, or combined
with this modest flex, does not necessarily cause tearing. These controls expose
missing world orientation instead. The AI-video failure may still depend on its
larger articulation, occlusion, appearance/masking, generated anchor, or inference
behavior. Those differ from the controls, so its precise cause remains unresolved.
Do not describe the model as intentionally camera-invariant from this test alone.

## Known-turn composition

Applying the exact known root rotation to no-turn recovered articulation preserves
its shape and restores the overall turn. Ending centered symmetric nearest-vertex
p95 distance / body height falls from 0.3307 for combined recovery to 0.0724 for
this oracle. The mean of that per-frame statistic falls from 0.2010 to 0.0711.
These approximate distances include generated-shape mismatch; they are not
correspondence truth or anatomical scores. Initial one-way nearest-vertex p95
registration error is 0.0314 of body height.

This uses **both exact yaw and an independently rendered no-turn video**. It does
not recover either from the combined clip or fix the AI hop. It supports testing
an explicit global-heading estimate separately from articulation. Evaluate that
estimate on this known-turn control before adding it to the production path.
Keep paw displacement and shape checks: rotating an inaccurate local pose does
not repair its limbs.

The subsequent [image-heading test](dog-actionmesh-heading-tracker.md) estimates
the turn from the combined clip and original static mesh, then composes it with
the combined recovery. It removes both oracle dependencies on this controlled
case (0.46° mean heading error); AI-video robustness remains untested.

The authors distinguish per-frame and whole-sequence alignment in their
[evaluation protocol](https://arxiv.org/html/2601.16148v2#A3): per-frame alignment
can remove orientation errors that a sequence-level comparison retains. Our
measurements are a case diagnostic, not a reproduction of their benchmark.

## Saved evidence and workflow consequence

- `three-way-control.gif` / `.mp4`: known input over actual recovered surface,
  three columns, all native poses at 6 fps.
- `factorization-oracle.gif` / `.mp4`: combined recovery versus the explicitly
  labeled known-turn composition. Neither is a new rigged asset.
- `measurements.json`, `paw-motion-diagnostic.json`, `initial-registration.json`:
  separate shape, orientation, motion and window evidence.
- Each case retains `truth.npz`, `processed/`, `checkpoint/`, `windows/`, and
  `output/`. Local truth was not uploaded for inference.
- `workflow-review.json`, `presentation-review.json`, `validation.json` and
  `gpu-stop.json`: reviewed scope, hashes, checks and stopped GPU.

Require heading/action agreement alongside deformation checks. A stable mesh that
ignores the turn must fail motion review. No solver defaults were promoted, no
original-mesh transfer or skeletal fit followed, and engine/game qualification
was not attempted. The earlier hop remains rejected.
