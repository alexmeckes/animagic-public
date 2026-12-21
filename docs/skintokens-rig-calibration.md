# Calibrate the existing SkinTokens rig before motion fitting

Keep the SkinTokens skeleton as the character's rig. The user's direction is to
improve that rig, not replace it with another animal control skeleton.

**SkinTokens prediction → binding/compression/transfer → rig calibration and
reserved articulation checks → freeze the rig version → motion fitting → export.**

This stage belongs once per character, before fitting new actions. It is separate
from neural inference and can run locally. Reuse the accepted rig version across
actions; every animation still needs its own motion/deformation/contact review.

## Separate the calibration layers

1. Audit coordinate conventions, hierarchy, limb identity, joint centers and
   bending directions. Rest geometry supplies a prior, not anatomical ground truth.
   A solver reaching a rotation bound does not prove the joint or limit is wrong.
   Check signed flexion and whether known feasible poses lie inside the bounds.
   The [crouch control](reviews/dog-crouch-control.md) found that grouping front
   elbows with hind knees excluded the intended bend even though the axes aligned.
2. Test the binding with fixed articulation probes. Identify nonlocal influences,
   seam discrepancies, paw collapse and distortion around the adjoining joints.
   Preserve the already corrected bind as the baseline.
3. Optimize one failing layer. For a weight repair, keep the skeleton and probe
   motion fixed. Couple authorized seam copies, preserve protected regions,
   normalize weights and check the final influence count. Do not make whole paws
   rigid across a wrist pivot to improve the distal score.
4. Reserve different poses and combinations for evaluation. Include neutral,
   isolated limbs, crouch, extension and asymmetric bends. Synthetic stress poses
   test deformation; they do not validate canine motion or contact.
5. Evaluate saved actions with exactly frozen motion before refitting any action.
   Then compare a refit using the same observations, camera, limits and budgets.
   Keep skin gains separate from any change in recovered pose.
6. Export both a neutral reusable rig candidate and an animated diagnostic. Check
   original mesh/texture, bones, weights, native times and intervening samples.
   Verify actual serialized weights: Blender can silently discard very small
   influences. The dog test preserves its failed raw neutral export and restores
   calibrated joint/weight buffers in a separate checked serialization step.

If a later experiment changes pivots/rest frames, preserve bone identities and
hierarchy and update the inverse bind transforms consistently. Neutral geometry
must remain unchanged. Existing animation transforms need re-evaluation; moving
the joints invalidates reuse of their old motion as an identical-pose comparison.

## Current implementation

The [dog calibration experiment](reviews/dog-skintokens-calibration.md) implements
the **weight-calibration component**. It fits one static four-influence binding
to 12 synthetic bends, then evaluates 40 reserved stress poses and three saved
motions. It preserves all 31 SkinTokens bones, pivots, hierarchy and original
nonzero influence supports. It does not yet optimize joint placement or learn
anatomical axes/limits.

The solve reduces average regional probe strain by 15.3%. The same-policy hop
refit still fails source fidelity and one paw's strain comparison. Therefore the
calibrated neutral rig is retained as a candidate; the refitted animation remains
rejected. This is an explicit dog-profile experiment, not an enabled shared
SkinTokens postprocessor, automatic anatomy detector or universal default.

Entry points, in order, from the repository root:

```sh
.venv/bin/python experiments/calibrate_dog_skintokens.py audit
.venv/bin/python experiments/calibrate_dog_skintokens.py optimize
.venv/bin/python experiments/test_calibrated_skintokens.py
```

Completed candidates refuse overwrite. The scripts use the immutable
`dog_turn_hop_structure/orientation` baseline and save to
`experiments/out/dog_skintokens_calibration`. The executable hop/export/render
adapters and protocols there preserve the exact comparison. Blender helpers
render the actual armature and save the reusable neutral rig. Packaging and
validation scripts retain separate calibration, action, skin and export results.

Before promotion, test more characters and known valid motions, validate regional
collapse as well as strain, and establish which anatomical probe profiles are
appropriate. A favorable aggregate cannot waive a worse local joint transition.
