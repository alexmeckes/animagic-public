# Agent-assisted animation finishing

Adopted 2026-09-20 after the spider tracking trial. The practical goal is a useful
rigged animation with a small, repeatable amount of agent cleanup. Fully automatic
recovery remains a research goal; it is not a prerequisite for delivering a good
assisted result. “Manual Astra tuning” means the agent inspects the source and
edits landmarks, pose constraints or bone animation through scripts/Blender.
It does not require the user to place every key.

```text
Reviewed AI video → motion recovery / fitting → existing target rig
  → inspect the whole action → bounded agent finishing
  → export actual skeletal animation → Blender and engine checks
  → source / before / finished comparison
```

This is an agent-operated finishing policy, not a new automatic CLI stage.
It applies to the existing human and animal routes. Retain SkinTokens where it
is the selected rig; finishing does not imply a new rigging or GPU job.

## When to finish instead of researching another tracker

Use this path when the action, timing and body motion are recognizable, the
mesh and rig stay coherent, and the remaining defects can be identified as local
pose, foot-placement, contact, intersection, jitter or ending issues. Accurate
automatic observations for every foot are not an entry requirement: the agent
can add reviewed observations and explicitly authored constraints.

If the action is fundamentally wrong, limb identity is unresolved throughout,
or the mesh breaks across much of the clip, diagnose that upstream failure.
Finishing is not a reason to hide a failed reconstruction. Separate a binding
repair from a motion edit if correct poses still damage the mesh.

## Finish one saved candidate

1. **Freeze the best candidate.** Keep source video, pre-cleanup motion, original
   geometry/materials, rig and skin weights. Create a separate candidate folder.
   List the visible defects and the times/limbs affected before editing.
2. **Make a small correction pass.** For a short clip, start with at most eight
   selected correction poses, one fitting pass and one targeted follow-up if
   review exposes a specific remaining defect. This is a starting work budget,
   not a universal solver constant; declare a different scope for longer clips.
   Let the agent mark feet/joints, adjust existing bone rotations or IK targets,
   and set explicit support/clearance constraints. Preserve bone lengths, skin
   weights and the broad action. Local interpolation should blend corrections
   into surrounding motion rather than flatten the whole animation.
3. **Distinguish evidence from choices.** A visible source tip is an observation.
   An occluded foot placement or inferred ground contact is an authored choice.
   Log which is which, plus intervals affected. Do not describe corrected keys
   as automatic recovery, and do not use those same keys as independent proof
   that the tracker improved. Correcting audit frames is allowed for delivery;
   those frames then cease to be held-out evaluation data for that candidate.
4. **Review the whole clip.** Compare source, frozen baseline and corrected mesh
   at normal speed, then inspect problem intervals and opposite views. Check
   the poses between corrected keys for pops, sliding, intersections, damaged
   joints and new tilt. Match the intended ending: a one-shot need not loop;
   a requested loop must survive the seam. Save what was actually inspected.
5. **Verify the actual deliverable.** Export bone-driven animation, reimport it,
   and check native and between-key playback in Blender and the target engine
   under the existing [skeletal delivery checks](skeletal-delivery.md). Show the
   actual exported mesh and its driving skeleton. Assistance does not waive
   motion, deformation, contact or playback checks.
6. **Stop when it is useful.** If the agreed quality checks pass, deliver the
   assisted result; zero manual edits is not an additional acceptance gate.
   Record remaining limitations honestly. If the bounded pass cannot fix the
   listed defects, preserve the best candidate and diagnose the specific layer
   instead of repeatedly polishing or launching unchanged recovery jobs.

No extra approval is needed for each reversible correction already authorized
by the task. Never invent user acceptance of the resulting animation.

## Record the cost and the actual automation boundary

Keep a short correction log: frame/time, limb or bone, defect, observation or
authored choice, operation, and result. Record corrected pose count, affected
duration, finishing passes, elapsed finishing time, any user intervention and
services actually used. These measures tell us whether the workflow is becoming
practical. Repeated correction patterns across cases are candidates for later
automation; one successful cleanup is not evidence of generalization.

Use the existing motion, deformation, playback, engine and visual review stages;
this policy adds no new status enums. “Agent-assisted” describes provenance,
not failure: an assisted clip can qualify when the relevant checks pass. An
unqualified clip remains diagnostic regardless of how it was produced.

## Current spider reference and remaining work

Continue from the [completed finishing pass](reviews/spider-agent-finish.md) in
`experiments/out/spider_walk_v2/video-guided/agent-finish/refined/`. It contains
nine additional correction poses across two passes, the unchanged calibrated
43-bone SkinTokens rig and body motion, and a verified skeletal export.
The earlier `video-guided/result/` is the preserved pre-finishing baseline;
do not restart the completed foot-pose correction pass from it.

The [game-walk follow-up](reviews/spider-game-walk.md) now supplies a separate
1.833333-second planted cycle in `experiments/out/spider_walk_v2/game-walk/smooth/`.
One contact fit and one interpolation follow-up pass the scoped flat-floor,
deformation, seam and actual skeletal export checks. Keep the earlier refined
result as the frozen source-motion baseline. Contacts and stride in the game
cycle are authored choices; this is not improved automatic recovery.
Normal-speed visual acceptance is still separate from the recorded sampled-frame
and numerical export checks. Terrain, turns and transition blending are untested.
Next evaluate repeatability on a fresh animal after reviewing this candidate.
The user's subsequent overlap/rigid-body feedback is addressed in the
[clearance and body-rhythm follow-up](reviews/spider-walk-clearance-body.md).
The current candidate is `game-walk/clearance-body-stride/`: it adds actual
leg-pair collision checks, retains gentle body movement, and shortens the authored
stride to avoid forcing a poor front-leg pose. Use its updated matched speed
0.187534 units/s. Keep `smooth/` as the baseline with the reported defects.
The subsequent [front-bend correction](reviews/spider-front-bends.md) is now the
current candidate, `game-walk/stable-front-bends/`. It addresses user-reported
knee wobble while keeping the preceding body animation, rear legs and foot
targets fixed. Review bend-plane stability separately from contact and clearance;
neither passing check guarantees visually convincing joint articulation.
Foot-tip reacquisition research is optional. The failed CoTracker trial remains
preserved, and this assisted result does not establish automatic recovery quality.

Evidence: [assisted spider fit](reviews/spider-video-guided.md),
[CoTracker coverage trial](reviews/spider-cotracker.md).
