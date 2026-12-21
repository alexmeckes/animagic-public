# Spider walk: leg overlap and body rhythm

The user identified leg overlap and a lifeless stationary torso in the first
planted walk. The preserved baseline is `game-walk/smooth/` under
`experiments/out/spider_walk_v2/`. Its earlier passing contact and seam checks
did not cover inter-leg intersections; do not treat those scores as whole-motion
acceptance. User acceptance of that candidate is unset, with these defects logged.

## Diagnosis

A new all-leg-pair triangle audit at 120 fps confirmed crossings between front
branches `bone_27` and `bone_31` from approximately 0.56 to 1.02 seconds, plus a
small crossing between `bone_35` and `bone_39` at the seam. The audit uses actual
Godot imported skin and regions assigned from mean branch skin weights, excluding
triangles sharing welded vertices. It does not check torso containment or provide
a continuous-time collision guarantee.

The selected replacement is `game-walk/clearance-body-stride/`. It passes the
scoped checks below; aesthetic/user acceptance remains unset.

The previous loop fit explicitly replaced torso movement with its mean pose.
The source interval and prior source-fit body angles contain small motion:
approximately 0.6 degrees of variation, with lateral travel. This finish uses
the prior orientation curve as a two-harmonic periodic reference, amplifies its
variation threefold, and authors small gait-coupled lateral sway and vertical bob.
The bob is a styling choice, not recovered video depth. Net travel remains
external to the in-place clip.

## Bounded trials and failures

1. `clearance-body/`: framewise capsule clearance with fixed sole targets.
   Fewer collision samples, but the optimizer switched knee routes between
   adjacent frames. Native sole fits concealed between-key floor penetration
   and sliding. Contact, floor and seam checks failed. This is rejected.
2. `clearance-body-periodic/`: six-harmonic periodic leg corrections and a
   consistent knee-height routing prior. Actual engine triangle crossings fell
   to zero, and contact/seam checks passed. However, a front leg bent too sharply;
   two edges at its hip exceeded the declared strain limit (max 1.699 versus 1.6).
   Passing collisions cannot waive this shape failure. This is rejected.
3. `clearance-body-stride/`: a separate stride-reach hypothesis. Shorten the
   authored fore/aft stroke to 80%, move both front-foot paths 0.025 units forward,
   and constrain actual surface strain in the same periodic fit. Reduce matched
   travel speed by the same 20%; preserve stance timing, original mesh, materials,
   calibrated SkinTokens skeleton and weights. One 450-iteration fit is the budget.

The first two trials remain intact. No cloud inference, tracking, generation or
rigging service was rerun. Each correction is assisted gameplay motion and must
not be described as improved automatic reconstruction.

## Selected result

The third fit passes native and between-key validation on the actual exported
43-bone GLB. There are no morph targets. Blender roundtrip maximum error is
0.000000554 units and Godot imported-skin error is 0.00002767 units over 221
samples at 120 fps. Original rig files and frozen baseline artifacts are retained.

| Check | Selected result |
| --- | ---: |
| Leg-pair triangle crossing samples | 0 / 221 |
| Stance slip speed, p95 | 0.006052 units/s |
| Maximum stance displacement | 0.000501 units |
| Minimum surface height | -0.001933 units |
| Loop position seam | 0.000000138 units |
| Loop velocity difference, maximum | 0.065745 units/s |
| Surface edge-length ratio, p99 / maximum | 1.068 / 1.451 |

The loop remains 1.833333 seconds; matched game travel is now **0.187534
units/second**, reduced with stride length. Using the old 0.234417 speed will
reintroduce sliding. Scale speed with model scale and animation playback rate.
Body orientation ranges are approximately 1.54, 1.92 and 0.98 degrees across the
three local axes; lateral displacement spans 0.006 units and vertical bob 0.004.

Reviewed all 45 rendered poses from each of two opposing views, ordered actual
Godot cycle/seam sheets, and before/after and skeleton-overlay samples. No gross
tear is visible. Three complete engine-rendered cycles are included in the MP4
and GIF. The agent did not independently watch continuous normal-speed playback;
visual style acceptance is separate. Small floor overlap remains, and torso
containment, uneven terrain, turning and transitions remain unqualified.

Deliverables in the selected folder:

- `spider-before-after.gif` / `.mp4`: frozen loop beside the replacement.
- `spider-game-walk.gif` / `.mp4`: actual Godot playback of the replacement.
- `spider-loop-source-and-rig.mp4`: source beside actual mesh and bone overlay.
- `spider-walk.glb`, `spider-walk.blend`, `godot-preview/project.godot`.
- `spider-walk-game-test.zip`: the new asset, preview, evidence and use instructions.

## Process lessons

- Test neighboring limb surfaces as well as feet and floor. Planted toes do not
  imply that knees or upper legs clear each other.
- Preserve deliberate torso rhythm when extracting an in-place loop; removing
  net travel does not require freezing all body motion.
- Use a consistent periodic correction across the stride. Independent pose fits
  can switch between different knee configurations while hitting every toe goal.
- Check skin strain independently. When prescribed foot paths force a poor pose,
  change the authored stride or foot spacing before distorting the existing rig.
- Recheck actual export interpolation after edits; retain failed candidates and
  record visual acceptance separately from numerical results.
