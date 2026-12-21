# Beagle hurdle: pre-jump pose fidelity

The user rejected the centered recovery's pre-jump pose. Its reduced body strain
did not establish correct articulation. At roughly 1.3–1.8 seconds the source has a
low crouch with folded front legs and nearby front paws. The recovered front feet
instead split fore/aft like a running stride, visible from both sides and a new
three-quarter diagnostic view. This error is already in raw ActionMesh, before
original-surface transfer, rigging or skinning.

The first centering report's torso improvement is retained as a narrow result;
the animation remains rejected. Its old workflow review was archived before the
user feedback and current rejection were recorded. No source video was replaced.

## Bounded conditioning test

The default upstream shared crop includes every nonzero-alpha pixel. Exterior
mask residue as faint as 1/255 expanded the centered input's shared padded width
to 1,644 pixels; the opening dog used only 29.1% of that width. This reduces the pixels
available to distinguish folded, overlapping legs. It is a plausible contributor,
not an established explanation for the pose error.

The new case `experiments/out/dog_actionmesh_hurdle_foreground/` applies one shared
rectangle around the sequence's alpha>127 bounding boxes, with 20 pixels of margin.
The resulting crop is `[576,338,1204,826]`. All interior RGBA bytes are preserved
exactly; the discarded exterior pixels have alpha at most 3/255 across all 31 frames.
The effective padded model crop becomes 717 pixels wide, so the same dog occupies
66.7% of its width. No per-frame scaling or new smoothing is introduced.

Keep the previous XY centering, source, masks inside the crop,31 native poses,6 fps,
seed 44,100/30 steps and temporal windows. Save crop origin with the prior inverse
translations. Both horizontal and vertical global motion remain separated; these
offsets do not establish a physical 3D root trajectory. The anchor mesh can change
with crop occupancy, so this is a conditioning experiment, not a fixed-mesh fit.

Budget: one completed inference. Primary review: every frame 7–11 (1.167–1.833s),
checking front-leg folding, chest compression relative to paws, and hind-leg
compression. Review all 31 frames for body, limb, head/tail and landing regressions.
There must be visible pose agreement to retain a repair; low edge strain alone
cannot pass this test. Inspect an additional fixed three-quarter angle to avoid
mistaking side-view overlap for matching limb motion.

Supplementary descriptors track fixed low/front surface patches, split by side in
each mesh's first pose. Their fore/aft separation can corroborate the visible stride
error, but they are not anatomical joints or calibrated source 3D measurements.
The initial centered result has almost equal front-patch Y coordinates; at frame 9
they differ by 0.262 mesh units, about 58% of its first-pose height. Their lateral X
separation does not increase: this should not be called measured sideways splay.

## Reproduction

- `experiments/prepare_hurdle_foreground.py`: shared crop, pixel-preservation audit,
  hash-bound inputs, protocol and all-frame conditioning sheets.
- `experiments/dispatch_dog_hurdle_foreground.py`: isolated cached-runtime inference
  with durable job receipt, bounded connection retries, download and GPU stop.
- `experiments/render_hurdle_pose_views.py`: additional three-quarter diagnostics.
- `experiments/audit_hurdle_front_phase.py`: fixed-patch motion descriptors.
- `experiments/package_hurdle_foreground.py`: centered-source/before/test comparisons,
  all five pre-jump samples, and native-rate GIF/MP4 views.

TypeSafe skill guidance was consulted for separating observations from inferred
explanations. No TypeSafe API judgment is needed for these pixel/geometry checks
and no judgment can override the user's rejected animation.

## Result: front-leg pairing improves; full pose remains unfinished

One new ActionMesh inference completed. All 31 raw poses were inspected from both
sides, and frames 0, 7–11, 14, 17 and 30 from a fixed three-quarter angle. No
real-time playback review is claimed. The new crop recovers front feet moving
together through preparation instead of splitting fore/aft. It still reaches too
far forward with insufficient visible elbow folding to match the source crouch.
The hind-leg shape and chest compression also remain imperfect. Retain this as a
partial conditioning improvement, not a passed pre-jump pose.

The front surface-patch mean fore/aft gap during frames 7–11 falls from 47.64% to
0.86% of the corresponding first-pose height. Both front feet remain visually
distinct in the three-quarter view. This corroborates the pairing improvement;
it does not establish elbow angle, contact or accurate hidden-side motion.

Later frames still have severe local issues: thin/distorted feet, chest/forelimb
surface artifacts and a fork-like tail artifact after the main leap. The tail and
hind-foot artifacts are more apparent than in the centered baseline. The raw
sequence is not qualified for original-mesh or skeletal delivery.

| Own-rest descriptor at final frame | Centered baseline | Tighter crop |
| --- | ---: | ---: |
| Y extent ratio | 1.074 | 0.927 |
| Edge absolute log-strain p95 | 0.814 | 0.773 |
| Edge-length ratio p99 | 3.095 | 3.235 |
| Fraction of edges stretched beyond 3× | 1.06% | 1.16% |

This is another example of a lower aggregate strain statistic coexisting with
bad local shape. New topology has 19,983 vertices / 39,972 triangles, versus
20,000 / 40,000 in the centered baseline. No common-vertex anatomical equivalence
is assumed. A new crop also regenerates the anchor, so the result does not isolate
image resolution from anchor quality or shape.

Model loading after imports took 24.3 seconds; inference took 256.0 seconds. The
pod session took 836.9 seconds, with slow startup/imports recorded separately.
Input hashes match the reviewed files; final pod status is **EXITED**. No new video,
TypeSafe API call, original-surface transfer, skeleton fit or SkinTokens inference
ran. Nothing was promoted as a default or accepted on the user's behalf.

Watch `comparison.mp4` / `.gif` for centered source pose, old recovery and tighter
crop recovery; use the `-opposite` variants for the other side. The source panel
is deliberately centered to compare articulation. World travel remains separate.
The GIF repeats a one-shot at its native 6 fps; the MP4 duplicates poses at 24 fps
without interpolating motion. `prejump-comparison*.jpg` retains all five primary
poses, and `threequarter-*-review.jpg` retains the additional angle.

Next work should address visible limb folding with source-derived observations
and anatomical motion constraints, while separately auditing the temporal-boundary
deformation. Better framing is useful preprocessing, but it did not supply a
complete articulated-motion model. Do not substitute another crop/seed sweep or
skin-weight change for that unresolved pose problem.

The [tail/hind-leg audit](dog-actionmesh-hurdle-rear.md) records the user's subsequent
feedback and measures the regression regionally. Tail damage is visible before the
second temporal window, so the handoff is a propagation hypothesis rather than an
established sole cause. No further inference was needed for that diagnosis.
