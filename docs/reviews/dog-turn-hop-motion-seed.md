# Turning hop: motion-predicted seeds for sequential tracking

**Result: first paw lift improves, but the fast turn and landing still fail.
Reject this candidate for transfer; retain it as a decoder/refiner diagnostic.**

This follows the [sequential surface tracker](dog-turn-hop-sequential.md) on the
same beagle and original AI video. The user approved a bounded test of frames
15–19, replacing rigid initialization with a learned one-step motion prediction.
No new source video, Stage I generation, spatial decoding, rig or SkinTokens ran.

## Method and controls

Start from the original intact frame 15. For each transition to frames 16–19,
query the ActionMesh Stage II temporal autoencoder with the actual corrected
previous mesh's vertices and normals. Reuse the saved 16-frame latent context
15–30. Source alpha is `(previous_frame - 15) / 15`; target alpha is
`(target_frame - 15) / 15`. Convert between the original native and exported
coordinate systems exactly as in the saved decode. Model weights stay float32
with bfloat16 autocast, and prediction mode is `direct`.

Use this articulated output directly as the surface refiner's seed. Do not add
rigid ICP. Assign spatial target ownership around this seed. Everything after
initialization remains the previous refiner: four-hop local rigidity, equal
forward/reverse attraction of 0.08, seed prior 0.001, 60 iterations, distance
limit 0.20 opening height, normal dot at least 0.3, reciprocal locality, and
target component area at least 0.5% of the total. Ownership is inferred geometry,
not observed anatomical identity. Withheld forward matches have zero attraction.

Two controls pass with **zero coordinate error**:

- The new CPU wrapper reproduces the prior frame-16 refinement when supplied
  its exact saved rigid seed.
- The first GPU prediction reproduces the saved original window-15–30
  frame-16 prediction. That same call supplies this candidate's first seed.

The replay control refers to that window's prediction, not the original final
animation's frame 16, which came from an earlier window. This avoids falsely
declaring a decoder mismatch based on overlapping-window ownership.

The trial isolates a changed seed/owner initialization bundle. It does not
separate the benefits of the articulated coordinates from changed owner maps,
nor prove that rolling corrected meshes remain within the decoder's training
distribution.

## Observed result

Agent review inspected all five poses in opposing and quarter-view contact
sheets, with full-size frame-17 prediction/refinement and frame-19 refinement.
Columns show source, original raw recovery, previous sequential tracker, neural
seed, refined candidate and independent spatial target. Cameras, lighting and
coordinate conventions are unchanged from the earlier spatial review.

Frame 16 lifts the front paws more convincingly than the rigid-seed tracker.
At frame 17 the neural seed already stretches body/limb surfaces into sheets;
the refiner removes much of that stretching but produces incorrect limb/body
arrangement. Frame 18 repeats this pattern. By frame 19, the prediction and
refinement retain the wrong body orientation and splayed/lifted limbs rather
than the source's landing crouch. The independent target also contains broken
limb evidence during the jump. The first-pose improvement is not a successful
action recovery.

| Frame | Previous tracker: surface p95 | Neural seed: surface p95 | Refined: surface p95 | Neural seed: edges >2x | Refined: edges >2x |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 | 9.71% | 7.41% | 3.90% | 5.37% | 0.13% |
| 17 | 16.95% | 9.49% | 16.69% | 14.42% | 0.33% |
| 18 | 21.35% | 15.13% | 29.97% | 11.62% | 0.33% |
| 19 | 18.01% | 27.36% | 26.81% | 4.76% | 0.25% |

Surface distances use the worse direction's p95 distance, normalized by original
opening height, from 20,000 deterministic area-weighted samples per mesh. They
measure discrepancy against noisy spatial predictions, not ground-truth pose
error. Edge ratios use original frame-0 rest lengths. Spatial proximity alone
does not detect incorrect vertex identity or body structure.

At frame 17, whole-mesh accepted forward coverage is 31.1%; one hind-paw patch
has 0% and the tail patch 0.3%. At frame 18 one front-paw patch has only 11.2%.
Patches are fixed opening-bbox approximations, not reviewed semantic landmarks.
All four fits reach their iteration budget without convergence. No contact,
collision or temporal-smoothness qualification is claimed.

**Inference:** this is not solely a rigid-seed problem. The first control is
exact, yet learned vertex prediction reintroduces severe local distortion even
with corrected previous geometry. Shape regularization can suppress that
distortion while keeping or worsening the wrong pose. The feedback sequence
does not identify whether later decoder failure comes from ambiguous latents,
corrected-anchor distribution shift, or the correspondence model itself.

The next bounded hypothesis should introduce anatomical identity/structure
through this same short interval: explicit torso and limb/paw tracks guiding
an intact mesh or clean skeleton, with missing evidence kept unknown. Do not
simply increase smoothing, run a longer rollout, or transfer this rejected
candidate. That proposed follow-up has not run and is not a promoted default.

## Execution and artifacts

One A100 session, four Stage II calls and four CPU refinements. Imports took
289.2 seconds, decoder loading 23.4 seconds, and the worker completed in 437.5
seconds. Actual decoding totaled 3.3 seconds; refinement totaled 121.5 seconds.
Peak allocated GPU memory was approximately 2.57 GB. The pod session lasted
500.3 seconds including startup/retrieval and is verified `EXITED`.

All outputs were retrieved with file hashes verified. Validation checks frozen
inputs and scripts, both controls, original topology, unchanged frame 15, actual
corrected-to-next-step feedback, normalized frame times, seed hashes, nearest
target ownership, zero weights for withheld forward matches, and finite arrays.
It also decodes all six movies and verifies exactly five frames at 6 fps native
or 2 fps for 3x slow inspection. Technical checks pass; visual/action review
rejects the candidate. No user acceptance is recorded.

`experiments/out/dog_turn_hop_motion_seed/` contains the frozen protocol, worker,
input hashes, per-step predictions/corrections/match maps, run record, controls,
measurements, validation, review, renders and comparisons. Main comparisons are
source / previous tracker / motion-aware tracker. Slow GIFs explicitly repeat
only frames 15–19 for inspection; no full animation or loop is implied.

The representation is a constant-topology dense mesh diagnostic. No original
textured mesh transfer, skeleton, skin, game export or engine validation was
performed. The installed TypeSafe skill and live building guide were consulted;
this bounded numerical experiment requires no new semantic API judgment or
TypeSafe call. Numeric validation and direct visual review remain separate.
