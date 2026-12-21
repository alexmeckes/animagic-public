# Fresh boar: AI video to skeletal game animation

2026-09-22. This is a new low-poly animal and a new walking video, following the
nonhuman route rather than reusing the spider or dog assets. The full case is in
`experiments/out/boar_walk/`. It is an informative single-case result, not a
promoted default for other animals.

## What was produced

1. Hunyuan LowPoly made a textured 2,295-vertex / 2,604-triangle boar with four
   distinct legs. Kling made a 121-frame, five-second AI walk at 24 fps. It
   includes a roughly 0.6-second opening hold and intermittently hidden far
   limbs. BRIA supplied 31 foreground frames at 6 fps for reconstruction.
2. One SkinTokens GPU prediction generated a 28-bone skeleton and skin for the
   original boar surface. One ActionMesh GPU run recovered 31 frames of raw
   dense motion. The unchanged recovery has 19,669 vertices and 39,346 faces;
   a single frame-zero registration is held for all frames.
3. Fixed anatomical regions and local rigid patches transferred that motion to
   the original mesh topology. The opening pose matches the original to
   numerical precision. A bounded joint fit drove the unchanged SkinTokens
   hierarchy and weights; its surface p95 distance to the transferred target is
   2.28% of boar height. Six early challenge poses were fit and four isolated
   distal-leg bends checked before the full fit.
4. `boar-walk-rigged.glb` contains the original texture, one skin, 28 animated
   bones, one five-second animation and zero morph targets. It is the
   source-aligned one-shot. `boar-walk-loop.glb` is a separate 1.67-second
   gameplay cycle derived from two repeated gait periods in source frames
   6–25. It closes to the identical pose. This periodic edit is explicit, and
   it differs from the faithful five-second recovery.
5. The saved `game_preview/project.godot` opens either clip (1 for one-shot,
   2 for loop). `delivery/ai-vs-godot-vs-rig.mp4` synchronizes the AI source,
   actual Godot playback, and an x-ray overlay of the same exported bone
   hierarchy. `cycle/godot-three-lap-preview.mp4` shows three real Godot loop
   repetitions. The original raw recovery is still separate.

The [three-lap Godot loop preview](../media/boar-game-loop-godot.mp4) is also
checked into the repository so the selected result can be reviewed without
the local experiment cache. The skeletal GLBs and full evidence remain local.

## Verification and quality limits

Both exported GLBs were reimported in Blender and evaluated at 120 fps, including
between-key times. Maximum vertex disagreement with the fitted reference is
0.0000096 for the one-shot and 0.0000052 for the cycle. Godot 4.7 imported the
actual skins and animation tracks; its 120-fps CPU skin results differ from the
Blender references by at most 0.0000317 normalized units for both clips. Godot
also rendered each clip. The loop was advanced for three full laps in the
engine; corresponding boundary poses differ by at most 0.0000002 units.

The walk remains a **qualified skeletal export, not fully qualified foot
contact**. The one-shot's lowest vertex falls 0.033 units below the inferred
rest-pose floor; the loop falls 0.028 below it. Hoof tips and rear ankle shape
remain imperfect. An isolated 30-degree rear-leg bend showed p99 edge ratios up
to 1.42. The bounded root-height correction eliminated floor penetration, but
worsened p95 surface fidelity from 2.28% to 5.41% of height, so it was rejected.
No contact-phase observation or collision test justifies a more aggressive fix.
The loop is periodic and viewable, but exact planted-hoof support and source-true
hidden-side motion are still unknown. Explicit user visual acceptance is unset.

The machine-readable record is `workflow-review.json`. Detailed evidence is in
`skintokens/isolated-probes.json`, `dense/metrics.json`, `fit/metrics.json`,
`fit-assisted/metrics.json`, `delivery/audit.json`, both `delivery/roundtrip.json`
files, both Godot parity files, and `cycle/godot_check/loop-three-review.json`.
Keep the failed finish trial and the one-shot baseline for comparison.

## Effort and remaining work

One model, one video, one SkinTokens prediction and one ActionMesh recovery were
used. The public-rate model/video estimate was $1.16, not a billing receipt;
RunPod migration and local processing are separate. The only assisted finishing
trial was rejected. The gameplay cycle is one bounded derivative from the saved
fit, with no new inference. Future work should target hoof contact and rear
ankle binding on the frozen motion and compare each repair against both saved
exports. Do not repeat the GPU stages to address a local contact defect.

**Follow-up (2026-09-22):** The [bounded hoof-support trial](boar-contact-local-fit.md)
was rejected: lifting hooves toward the rest-mesh floor worsened agreement for
source-visible soles. The [source-floor audit](boar-source-floor-and-belt.md)
found the first negative hoof heights in aligned raw ActionMesh recovery, before
dense transfer or skeletal fitting. The video's actual ground plane and in-place
speed remain uncalibrated. Resolve that source/recovery ambiguity before another
contact-constrained fit; preserve the selected one-shot and gameplay loop. The
[operating workflow](../locked-animation-workflow.md) now makes this a prefit gate.
