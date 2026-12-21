# Turning hop: surface-guided tracking correction

**Result: rejected. The stretched sheets largely disappear, but the body and
limbs remain incorrectly arranged. Surface coverage gets worse during the turn.**

This follows the [independent-shape diagnosis](dog-turn-hop-latent-shapes.md).
The user chose to improve mesh-point tracking before switching to a rig-based
motion fit. This trial uses the same beagle, video, frozen tracked mesh and
independently decoded spatial shapes. It changes frames 15–30 only; frames 0–14
and all original artifacts remain unchanged.

## Method

Initialize each tested frame from its original ActionMesh vertices. Alternate
nearest-spatial-surface-vertex matching with topology-connected local rigidity,
using the intact opening mesh as the rest reference. Keep the existing vertex
IDs and faces. This is a local CPU refinement of saved tracking outputs, not
retraining or a modification inside the learned decoder.

Use one fixed configuration: four-hop neighborhoods, surface weight 0.08,
original-prediction weight 0.001, and at most 60 iterations. Reject a match if its
distance exceeds 0.20 opening body height, its normal dot product is below 0.3,
its reverse nearest match lands outside the same four-hop mesh neighborhood, or
its target component has less than 0.5% of total surface area. Weight surviving
matches by `(1 - (distance / limit)^2)^2`. Disconnected components remain visible
in diagnostic previews even when they are excluded from fitting.

Unmatched vertices receive no spatial target attraction. Local rigidity, a
proximal hold and the weak original-prediction prior still act on them. This is
an inferred continuation, not observed limb position. The reverse-match rule
detects some many-to-one geometric ambiguity; it does not establish front/hind
or left/right identity. No manual anatomical landmarks, heading correction,
temporal smoothing, new source, GPU inference, SkinTokens or rig fitting ran.

## Controls and results

On an exact rigid transformation of the actual dog, the maximum coordinate
change is 4.41e-14. With deterministic Gaussian position noise on that known
pose, RMS error drops from 2.582% to 0.00322% of body height. This passes the
declared control; it tests local recovery around known correspondence, not
recovery from articulated limb swaps.

The complete local run took 183 seconds. All 16 animation fits exhausted the
60-iteration budget without reaching the convergence tolerance. This is a
bounded trial, not a claim about the optimum of all registration methods.

| Ending-frame measurement | Original | Earlier shape-only repair | Surface-guided correction |
| --- | ---: | ---: | ---: |
| Edges longer than 2x rest | 19.56% | 3.30% | 0.36% |
| Edge-length ratio p95 | 6.01 | 1.74 | 1.25 |
| Mesh-to-target distance p95 / height | 19.70% | 9.48% | 8.87% |
| Target-to-mesh distance p95 / height | 6.15% | 21.91% | 29.21% |
| Symmetric distance p95 / height | 19.70% | 21.91% | 29.21% |

Distances use 20,000 area-weighted points on each surface with fixed seed 442.
They measure agreement with a noisy reconstruction, not source accuracy. The
two directions must remain separate: mesh points can get closer to some part of
the target while leaving its other parts uncovered. A one-way score would
incorrectly make this candidate look successful.

At frame 15, symmetric distance improves from 3.35% to 1.73% of height. At the
failed jump (frame 17), it worsens from 14.20% to 16.96%; at frame 18, from 19.39%
to 30.32%. Whole-mesh match coverage falls from 93.8% at frame 15 and 90.6% at
frame 16 to 50.9% at frame 17. One approximate hind-paw patch has no accepted
matches there. At frame 30, coverage is 63.8% overall, but only 12.9% for one
hind-paw patch and 25.2% for the tail patch. These are fixed opening-bbox patches
reused from the earlier repair, not reviewed anatomical labels.

All changed poses were inspected from both sides and a quarter view, beside
source, raw mesh and independent target. The earlier three-view review covers
the byte-identical opening segment. Large ribbons are replaced by a smoother
surface, but the dog stays wrongly twisted/upright with displaced or crossed
legs and a poorly placed tail. It does not recover the four-legged landing and
finish seen in the source or the broad shape of the independent target. No
original-mesh transfer or game delivery is justified.

## Interpretation and next evidence

This tests a local correspondence refinement initialized by already damaged
tracking. Its gates can withhold bad evidence, but cannot supply the correct
limb identity. The observed result is consistent with a wrong local fit being
preserved by rigidity. It does not establish a unique cause: limited convergence,
one-way fitting attraction, initialization and broken target geometry all remain
limitations. No parameter sweep or default promotion follows this result.

A distinct tracking experiment would start at a last verified intact pose and
establish correspondences through the turn, with bidirectional target coverage
and identity evidence for the limbs. It should first test the frame-16-to-18
transition, including the missing geometry at frame 17, rather than initialize
every difficult frame from its already-torn mesh. A symmetric fitting term alone
still cannot establish limb identity. This is a proposal, not an implemented or
validated prevention method.

Follow-up: [sequential tracking](dog-turn-hop-sequential.md) now tests that
direction. It improves the late body and surface coverage but misses the rapid
limb articulation. This does not change the rejection of the trial above.

## Artifacts and delivery status

`experiments/out/dog_turn_hop_surface_guided/` contains the protocol, controls,
evaluation policy, per-iteration records, last-solve match masks, candidate arrays,
measurements, validation and hash-bound agent review. Three 31-frame comparison
movies/GIFs show source / original / corrected mesh; four-column contact sheets
also include the independent spatial target. Playback is 6 fps with no inserted
poses; repeating the GIF does not qualify a seamless loop.

The actual representation is a fixed-topology recovered surface diagnostic.
No skeleton, skin, original textured mesh, skeletal export, calibrated contact,
collision test, engine playback or user acceptance is claimed. All work used
local CPU/Blender; no cloud GPU was started. Prior rejections remain in force.

Reproduction scripts in `experiments/`: `surface_guided_tracking.py`,
`fit_turn_hop_surface_guided.py`, `measure_turn_hop_surface_guided.py`,
`render_turn_hop_surface_guided.py`, `package_turn_hop_surface_guided.py`, and
`validate_turn_hop_surface_guided.py`.
