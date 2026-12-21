# Turning hop: sequential surface tracking from an intact pose

Follow-up: the [bounded motion-seed trial](dog-turn-hop-motion-seed.md) improves
the first paw lift but still fails the turn/landing. This report and its saved
candidate remain unchanged as the previous tracking baseline.

**Result: retain as an improved tracking diagnostic, but reject for animation
transfer. The body survives the turn and the finish fits much better; the rapid
leg poses and landing crouch are missed, with a misplaced hind paw remaining.**

Same beagle, source video and cached spatial predictions. The previous
[surface-guided correction](dog-turn-hop-surface-guided.md) initialized every
pose from its already-damaged tracked vertices. This trial starts from original
frame 15 and carries its own corrected output forward through frames 16–30.
Original frames 0–15 remain byte-identical. No later raw pose initializes a fit.

## Method and boundaries

Each transition first fits a single rigid transform from the previous mesh to
the current spatial surface: symmetric nearest-point ICP, up to 40 iterations,
8,000 deterministic samples, 75% residual trimming, and no rotation sweep.
This aligns the object before fitting its articulation. It is geometric
registration, not a calibrated source-camera or heading estimate.

Then fit with equal forward and reverse surface attraction (0.08 each), the
original four-hop local-rigidity graph, a 0.001 prior to that transition's rigid
seed, and at most 60 iterations. Reverse attraction uses up to 30,000 spatial
vertices, averages contributions at each source vertex, and respects confidence.
It is sampled by spatial vertex, not by surface area; evaluation independently
uses area-weighted samples in both directions.

Assign each spatial target vertex to its nearest previous-mesh vertex after
rigid alignment. Freeze those owners during that transition. Candidate matches
must remain within the owner's four-hop topological neighborhood. Preserve the
previous distance (0.20 opening height), normal (dot >= 0.3), reciprocal-locality
and component-size (>= 0.5% surface area) checks. Withheld points receive no
surface attraction; local rigidity and the seed prior remain active.

These owners are **inferred geometric continuity**, not observed anatomical
labels. Ownership is reset from the preceding result at each transition, so a
mistake can propagate. Missing limb evidence stays unknown. All finite bounded
poses are retained as a diagnostic even after local coverage fails; continuation
does not mean acceptance. No frozen-pose substitute is used.

This is one fixed method bundle: sequential initialization, rigid alignment,
two-way attraction and local ownership. It does not isolate which component
causes a change. It does not retrain ActionMesh or run its GPU decoder. No new
video, SkinTokens, original-mesh transfer, rig, skin or manual pose landmarks ran.

## Known-motion control

Track the actual opening dog through three known 15-degree yaw increments and
small translations. Reorder target vertices and faces so matching cannot exploit
their array IDs. At the middle step, remove the target faces touching one fixed
hind-paw patch; restore them at the final step. The declared bounds are RMS error
below 5% opening height and final paw-centroid errors below 6%.

The control passes. Whole-mesh RMS errors are approximately 0.00011%, 0.290% and
0.00170% of opening height. The missing paw's centroid error is 1.486% while
hidden and 0.00865% after reappearance. The hidden patch still has 21.4% accepted
geometric matches near remaining geometry: coverage is not a calibrated
visibility probability or proof that a paw was observed.

This establishes a bounded rigid-turn/occlusion control, not success on real
articulated motion, symmetric limb swaps, source-video fidelity or generalization.

## Animation result

All 15 transitions completed locally in a 235-second run including controls.
Each animation fit reached its 60-iteration budget without convergence. Every
saved previous-output hash matches the actual preceding candidate frame, and
reconstructing the rigid seed from that frame gives exactly zero coordinate
error. The raw later poses were not accidentally reused.

All changed poses were inspected from opposing sides and a quarter view beside
the source, original tracking, previous refinement and spatial target. Full-size
views of frames 17, 18 and 30 supplement those six contact sheets. The prior
hash-bound review covers the unchanged opening segment.

The sequential candidate retains a recognizable torso and separate legs through
the turn instead of the original ribbons or the previous refinement's twisted
upright body. The ending broadly approaches the independent target. However,
frame 16 does not lift/tuck the paws correctly, frame 19 does not reproduce the
landing crouch, and one hind paw remains curled/lifted at the finish. Source
motion and local limb deformation are therefore still rejected. Fixed camera
views do not establish calibrated source-facing or root-motion accuracy.

| Frame / phase | Original symmetric distance p95 | Previous refinement | Sequential |
| --- | ---: | ---: | ---: |
| 16 / takeoff | 2.62% | 3.03% | 9.71% |
| 17 / turn | 14.20% | 16.96% | 16.95% |
| 18 / landing approach | 19.39% | 30.32% | 21.35% |
| 19 / landing crouch | 10.04% | 20.08% | 18.01% |
| 30 / finish | 19.70% | 29.21% | 4.11% |

Distances are against the noisy independent spatial surface, divided by opening
height, using 20,000 area-weighted samples per mesh and seed 442. They are not
ground-truth pose errors. The improvement at the finish does not erase the
regressions during the fast action.

At the ending, edges longer than twice their rest length fall from 19.56% in
the original to 0.28% (previous refinement: 0.36%). No changed frame triggers
the predeclared local stretch/collapse flags. That numerical pass plainly does
not qualify the limbs or the action. Peak whole-mesh p95 frame-to-frame movement
over the changed interval is 0.534 body heights, versus 0.527 original and 0.340
previous refinement; this is not evidence of improved temporal smoothness.

Whole-mesh forward match coverage rises from 58.5% at frame 16 and 54.6% at
frame 17 to 86.9% at frame 30. Regional coverage exposes what the aggregate hides:
one front-paw patch has zero matches at frame 16, a hind-paw patch has zero or
almost zero through much of the jump/landing, and that hind patch has only 24.1%
coverage at the ending. Tail coverage is also near zero around landing. Regions
are fixed approximate opening-bbox patches, not reviewed semantic labels.

**Inference:** carrying coherent geometry forward helps prevent the catastrophic
body distortion, but the local ownership/distance restrictions and shape prior
can leave fast-moving limbs supported mainly by the previous pose. Broken
spatial jump geometry is another limitation. This bundle does not isolate the
contribution of each component, prove limb identity, or establish a universal
tracking fix.

Preserve this candidate as the better late-body tracking reference, while
retaining the original and earlier failure records. The next evidence needed is
limb-specific correspondence through the takeoff/landing transition, checked
against the source. Simply loosening all ownership gates risks restoring the
same limb swaps; a lower geometric distance cannot arbitrate anatomy. No new
experiment, manual repair, rig transfer or shared default promotion is implied.

## Artifacts and verification

`experiments/out/dog_turn_hop_sequential/` holds the frozen protocol and script
copies, control arrays, per-transition rigid transforms and histories, target
owner maps, correspondence masks, candidate arrays, measurements and reviews.
Every transition records hashes of its actual previous output and new output;
validation reconstructs the rigid seed from the prior saved frame. The full
video and rejected baselines remain immutable.

Main comparisons show source / raw tracking / sequential candidate. Five-column
contact sheets additionally show the previous repair and independent target.
All share the earlier fixed cameras, coordinates and lighting. Native samples
are 6 fps; no extra interpolated poses or temporal averaging is applied. A
repeating GIF is for inspection, not a qualified loop.

The representation is a constant-topology recovered mesh diagnostic. No skeleton,
skin, textured original mesh or game export is delivered. Contact, collision,
calibrated root motion and target-engine playback are not qualified.
