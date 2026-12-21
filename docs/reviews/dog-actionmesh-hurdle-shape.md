# Beagle hurdle: preserving local shape after ActionMesh

The shape-preserving fit visibly restores paw bulk and reduces the thin/fork-like
tail deformation. It does **not** fix the excessive backward curl of the ending
tail, the incomplete source crouch or the late transition. Retain this as a
promising geometry stage; the complete animation remains unqualified.

## Placement and controlled hypothesis

This is the novel-motion video-reconstruction path. A local CPU solve operates
on the saved raw ActionMesh sequence, **after mesh decoding and before original
character transfer, SkinTokens, rig fitting or skinning**. No GPU inference, new
source video, new latent motion or manual paw/tail pose edit ran.

The immutable baseline is `dog_actionmesh_hurdle_decoder/overlap`, the earlier
stride-8 result. The rejected last-write anchor trial is not used. All 31 baseline
frames and the shared opening topology are copied and hash-checked. The shape
reference is the recovery's own intact opening surface, not the original textured
character mesh. Inverse image-space travel remains saved but unapplied.

`experiments/shape_preserving_surface.py` implements screened local/global
as-rigid-as-possible fitting: each local patch may rotate, while its relative
vertex positions are encouraged to retain opening shape. A data term keeps the
answer near each recovered pose. The graph links vertices reachable within four
mesh-edge hops; it adds no proximity links across disconnected or merely nearby
limbs. Symmetric degree-normalized weights prevent dense patches dominating.

The fixed settings are four hops, data weight 0.03 and at most 20 local/global
iterations. The dog graph has 871,989 edges. The same settings were used for the
control and animal; no sweep followed. Each frame is fit independently; there is
no temporal averaging. This is soft local rigidity, not a hard volume,
self-collision, joint-limit or anatomical model. The 20-iteration budget often
ends before the strict convergence criterion; these are bounded approximations,
not fully converged optimizer outputs.

## Independent shape control

An analytic tube bends through 1.3 radians with a known circular cross-section.
The damaged input shrinks the distal radius by 65% and adds seeded noise. A rigid
transform control is preserved within 2.1e-14. With the fixed settings:

- RMS error to known bent geometry: 0.02775 → 0.01294, a 53.4% reduction.
- Distal median distance to the known centerline: 0.0250 → 0.0711; truth is 0.0700.
  This descriptor also includes centerline error; it is not pure radius recovery.
- Fitting the clean bent input introduces RMS error 0.00913 and moves the distal
  ring center by 0.01881 relative to the unit-length tube.

The clean-control bias shows the cost of the shape prior. This is an independent
analytic appendage test, not held-out animal articulation or generalization.

## Animal result and motion changes

All 31 poses were inspected on ordered source/before/after sheets from both sides
and a three-quarter view, plus enlarged landing and ending renders. The paws keep
substantially more thickness and a recognizable foot shape. The tail no longer
has the same visibly collapsed/forked appearance, but its end curls back toward
the body and still disagrees with the source. The torso remains compact, and the
leap/landing sequence is recognizable. Pre-jump front-leg folding remains too
open; restoring shape does not recover missing articulation.

Mean per-frame regional edge absolute log-strain p95 across frames 1–30 falls
78.2% for the tail and 87.0% / 84.1% for the two hind patches. Final-frame values:

| Region | Before | Shape fit |
| --- | ---: | ---: |
| Tail | 1.303 | 0.259 |
| Positive-X hind patch | 1.622 | 0.165 |
| Negative-X hind patch | 1.334 | 0.138 |

The final positive-X hind patch's fraction of triangles below one tenth of rest
area drops from 15.7% to below 0.1%; the opposite patch drops from 8.9% to about
0.2%. These are surface deformation descriptors, not direct anatomical-volume
measurements or acceptance of contacts.

Positions are allowed to change: median correction is 0.72% of opening height,
p95 2.85%, and maximum 16.6%. Tail/hind regional centroid excursions remain within
about 2.4% of their baseline XYZ ranges; the two hind centroid corrections have
p95 about 1.1–1.2% of opening height. These comparisons show the recovered action
was not flattened wholesale, but they do not establish fidelity to true 3D motion.

The 23→24 tail step decreases only from 0.1949 to 0.1690 opening heights, and the
whole-mesh p95 step from 0.0682 to 0.0569. The inherited handoff is still present;
this solve has no temporal constraint. A smoother-looking surface cannot approve
that transition or the tail pose. No calibrated floor or far-side contact test,
engine playback, original-character transfer or rig/skin qualification occurred.

## Artifacts and decision

`experiments/out/dog_actionmesh_hurdle_shape/` contains three source/before/after
MP4/GIFs, nine full-pose sheets, the raw candidate arrays, constraint graph,
analytic control, regional measurements, motion-change audit and hash-bound
workflow review. The initial dog frame is retained exactly; the rigid solve was
checked independently before that retention. The local trial took about 73
seconds for the control, graph construction and 31-frame fit, excluding rendering.

Keep the reusable solver and this candidate as evidence for a local shape stage;
do not change production defaults or call the whole animation solved. The next
question is how to correct the remaining tail pose from source evidence while
preserving the recovered thickness, then validate on independent articulated
motion. More shape stiffness alone could preserve an incorrect bend more strongly.
