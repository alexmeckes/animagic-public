# Recommended path: human-first video to game animation

The user endorsed this as a good workflow after reviewing the smoothed Salvage
walk, run, jump and console-use collage: “we should save this workflow as a good
path” (2026-09-15). Save this as the preferred starting point for continued
human/humanoid AI-video-to-animation work on this character. Animal video takes
the separate route in the [current operating workflow](locked-animation-workflow.md).
This endorses the human route; remaining contact failures and production
acceptance stay separate.

```text
Action contract + existing character rig
  → AI video of a normally proportioned human doing the action
  → source review before GPU work
  → SAM-Body4D with clip-wide camera intrinsics
  → recovered human motion review in two views
  → early difficult-pose trial on the actual character rig
  → explicit transfer to the character's proportions
  → game loop / one-shot packaging
  → bounded temporal cleanup, with rejection and interpolation-only fallback
  → Blender + GLB export → actual Godot checks and playback
  → labeled motion collage and review
```

A machine-readable [workflow reference](../profiles/workflows/human-first-game-animation.json)
records the endorsement, stage order and exact local artifact hashes. It is a
reference manifest, not executable pipeline configuration.

For new runs, also apply the [skeletal delivery checks](skeletal-delivery.md):
test difficult target-rig poses before full transfer, keep local deformation
separate from motion fidelity, verify actual engine interpolation between exported
keys, and show the actual bone-driven character in review. These process additions
do not change the saved suite artifacts or retroactively qualify its contacts.

## Saved reference result

- Character: original Salvage deckhand and conditioned SkinTokens rig. This suite
  reused the rig; it did not run SkinTokens again or replace skin weights.
- Sources: four fresh human videos generated through
  `fal-ai/kling-video/v3/pro/image-to-video`, recovered on the GPU with SAM-Body4D.
- Actions: in-place walk/run loops, one jump in place, and one console-button
  interaction. The extra idle is a held opening pose, not a generated idle cycle.
- Baseline: `experiments/out/salvage_sam_game_suite/`.
- Smoother candidate: `experiments/out/salvage_sam_game_suite_smooth/`.
- Preview: [video collage](../experiments/out/salvage_sam_game_suite_smooth/smooth-collage.mp4)
  and [GIF](../experiments/out/salvage_sam_game_suite_smooth/smooth-collage.gif).
- Editable/exported assets: `salvage-game-suite.blend` and
  `salvage-game-suite.glb` in the smoother candidate folder; five named actions
  on one unchanged rig. `godot_preview/` is the interactive test project.
- Evidence: [full suite](reviews/salvage-game-action-suite.md),
  [smoothing trial](reviews/salvage-game-suite-smoothing.md), and the saved
  `workflow-review.json`, `engine-smoothing-review.json` and `collage-manifest.json`.

Large local outputs are not all Git-tracked. The tracked runbook, profile and
scripts describe the route; the listed local artifacts retain this exact result.
Do not describe a Git push as backing up those artifacts unless separately checked.

## Repeatable working sequence

Apply the cross-route [agent-assisted finishing policy](agent-assisted-finishing.md)
after transfer/cleanup and before final export verification when defects are local.
Keep the saved Salvage reference outputs intact; a new correction pass belongs
in a separate candidate with its assistance recorded.

1. **Define the action and playback.** Specify loop versus one-shot, in-place
   versus travel, facing, support/flight phases, and any fixed interaction object.
   Reuse the character rig and explicit bone mapping. Keep motion and skin changes
   separate. A new character needs its own mapping and deformation review.
2. **Prepare a readable human source.** Use a full-body human reference, visible
   shoes, sufficient headroom and a stationary camera. Ask for clear steady
   strides for loops; a complete action and natural finish for one-shots. Include
   a stable prop in the reference when testing interaction. Review the actual
   video: generated prompts do not guarantee timing, floor or camera geometry.
3. **Reject bad sources before inference.** Inspect the whole action and mark
   source phases. Save the video hash and source-review decision. Do not spend a
   GPU run attempting to repair a source that performs the wrong action.
4. **Run human recovery once.** Use the recorded SAM-Body4D clip-camera policy
   for the reviewed fixed-camera source. Save native poses, camera predictions,
   runtime revision, actual completion-call counts and logs. Share runtime
   bootstrap/cache across a batch; reconcile uncertain job submissions before
   retrying. Retrieve results and stop the allocated pod in `finally`.
5. **Review the recovered human before transfer.** Compare native-time source
   and recovered motion from the source side and an orthogonal view. Use a
   contrasting body material. Check root/depth jumps, facing, both limbs, holds
   and action timing. Save raw output hashes and the transfer-review decision.
   Camera-up is an assumption, not calibrated gravity; a plausible side view
   does not establish hidden-side accuracy.
6. **Transfer to the unchanged character.** Use the explicit landmark/proportion
   mapping and preserve target bone lengths. Save raw transfer separately.
   Horizontal root removal is a declared in-place game convention. Preserve
   vertical jump motion; record any floor adjustment. Diagnose foot/prop contacts
   on the actual skinned character, not only joint centers.
7. **Package the action.** For loops, select a full matching stride from reviewed
   steady motion, retain original seam errors, and check repeated playback.
   For one-shots, retain takeoff/landing/reach timing and the intended finish.
   Keep props fixed; moving a button onto the inferred hand is not successful
   contact recovery. Match walk/run phase for transitions.
8. **Reduce stutter without erasing the action.** Start with smooth interpolation
   that preserves native key poses. Test bounded local-pose cleanup only when
   key noise warrants it, saving a before/after comparison. Reject edits that
   exceed motion/contact bounds. The saved suite retained interpolation-only
   cleanup for walk/jump and bounded cleanup for run/use. Those choices and caps
   are case-specific evidence, not automatic rules for every future clip.
9. **Validate the delivered asset.** Preserve zero-based animation timestamps,
   skin influences and dense motion cadence. This smoother result is baked at
   120 fps and reviewed at 60 fps in Godot. Check every named action's exported
   poses, real looping/transitions, temporal metrics, foot surfaces, arm/body
   crossings and fixed-object contact. A Blender preview alone is insufficient.
10. **Make the result easy to review.** Deliver normal-speed and optional
    half-speed comparisons, a clearly labeled action collage, the actual rigged
    assets, and hash-bound review records. Separate route endorsement, numerical
    results, visual review and production acceptance.

## Implemented pieces and present automation boundary

| Stage | Current repository implementation |
| --- | --- |
| Action contracts / source generation | `profiles/suites/salvage-game-actions.json`, `experiments/game_action_suite.py` |
| Shared GPU session / worker | `experiments/execute_sam_game_suite.py`, `experiments/run_sam_body4d_gpu.py` |
| Human measurement and two-view evidence | `experiments/prepare_sam_suite_reviews.py`, `experiments/measure_human_fall_sam.py`, `experiments/review_sam_body4d.py` |
| Character transfer / cycle selection | `experiments/transfer_sam_game_suite.py`, `animagic/game_cycle.py` |
| Temporal cleanup | `experiments/smooth_sam_game_suite.py`, `animagic/rotation_continuity.py` |
| Assembly / export | `experiments/assemble_sam_game_suite.py` |
| Actual engine verification | `experiments/check_sam_game_suite.py`, `experiments/check_sam_game_smoothing.py` |
| Review presentation | Saved `collage_project/`, `experiments/package_sam_smooth_collage.py` |

This is an exercised, agent-operated workflow, not a generic one-command SAM
route in `animagic concept`. Existing suite scripts pin case names, paths, rig
mapping, phase intervals and—in the GPU launcher—a specific pod. For a fresh
animation, create fresh case/output identities and wire their reviewed inputs;
do not remove replay guards or overwrite these successful reference artifacts.
Human/source reviews, source phase annotation, mapping and prop registration
still require explicit work. The watcher prepares evidence; it does not approve it.
Credentials remain in the local environment, not this runbook or a profile.

## What is retained, and what still fails

The broad actions transfer recognizably, loops survive export, all five combined
actions pass pose roundtrip, and smoothing reduces matched Godot surface jerk
by approximately 31% walk, 76% run, 34% jump and 93% use. These are measured
temporal changes, not percentages of perceived quality or accuracy.

Feet still float or slide, some arm/body crossings remain, and the use action
misses the button and intersects the console. Smoothing also retained small
crossing/floor regressions, documented in the review. Single-bone hands do not
provide finger motion. Orthogonal renders expose the inferred body; they are
not additional observed camera views. Cross-character generalization is unproven.

The next substantive stage is **contact-aware character adaptation**: preserve
the recovered gesture while enforcing appropriate sole support and fixed hand
targets on the target proportions. Keep the current motion as a reference while
testing that stage. Do not respond to a contact failure by rerunning unchanged
GPU inference or weakening the whole action with more smoothing.

Direct retargeting from an available complete 3D motion remains a complementary
route and control. This human-first route is the recommended starting point for
human/humanoid AI-video-to-animation, including ordinary game actions; it does
not claim to recover animal motion.

The [MoCapAnything human-first retest](reviews/human-mocap-walk.md) is a promising
experimental alternative for the recovery stage. On the same walk video it uses
independent Soldier rest anatomy and no SAM poses as conditioning. Broad action
survives transfer, but feet/head and target contacts still need qualification.
Keep the SAM suite as the endorsed reference; one walking trial does not promote
MoCapAnything or establish an animal/general-skeleton workflow.
