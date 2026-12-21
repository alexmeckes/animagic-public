# Current AI-video-to-game-animation workflow

**Locked means the order of decisions and evidence required to ship a skeletal
animation, not one fixed recovery model or a claim of automatic quality.** This
is the short operating contract for new cases. The detailed
[animation workflow](animation-workflow.md), [skeletal delivery checks](skeletal-delivery.md)
and [review template](templates/animation-review.md) remain the full rules.
Keep the selected character and action, frozen baseline and explicit user
feedback attached to each case.

## Choose the motion route by anatomy

| Target and available motion | Starting route | Current evidence |
| --- | --- | --- |
| Human or humanoid target; AI video of a human action | [Human-first SAM-Body4D](human-first-game-animation.md), then explicit transfer to the selected rig | Saved Salvage game-action suite; contact and cross-character limits remain. |
| Nonhuman articulated target; AI video | ActionMesh surface recovery, original-mesh motion, then the selected rig (SkinTokens for the saved boar) | [Boar video-only + transfer](reviews/boar-walk-repeatability.md) is the selected reference. [Video + mesh input](reviews/boar-actionmesh-mesh-input-ab.md) is a separate promising diagnostic, not the default. |
| Suitable complete 3D motion already available | Explicit direct retargeting to the selected rig | A control and alternative to video recovery; still needs the same target-rig and delivery checks. |

An existing rig is reused unless the target mesh needs a new one. SkinTokens
provides skeleton and skin for a target; it does not recover the video's action.
SAM-Body4D and ActionMesh provide motion evidence; neither establishes
contact or a game-ready skeletal export by itself. Agent-assisted finishing is
part of the operating policy for a coherent candidate with local defects.

## Run and stop at these gates

1. **Declare the deliverable.** Freeze the original mesh, action, source, rig
   candidate, coordinate and root-motion conventions, and loop or one-shot
   intent. Save hashes and a review record. Separate the AI source, recovered
   motion, any original-topology dense target, fitted bones and final export.
2. **Review the source and rig before expensive recovery.** Reject a wrong or
   unreadable action. Mark visible/hidden limbs and support phases; record
   whether the source floor is calibrated, inferred or unknown. An in-place
   prompt does not supply a measured belt speed. Probe the rig's isolated
   limbs, skin weights and difficult action poses before a full fit.
3. **Recover motion once and inspect it before transfer.** For a human source,
   compare SAM-Body4D motion with the video from the source and an orthogonal
   view. For an animal, inspect ActionMesh timing, body/limb shape, hidden side
   and local surface strain in both views. Stop upstream when raw recovery is
   broken; a better skin fit cannot restore a missing action or torn mesh.
4. **Bring animal motion onto the original mesh.** The selected boar route uses
   video-only ActionMesh followed by explicit correspondence transfer. The
   native video+mesh branch may omit that transfer only after exact rest,
   topology, UV and source-view checks. Compare lower-leg strain and the whole
   action; source silhouette alone cannot select a winner. Save both candidates
   separately.
5. **Fit the fixed target rig.** Test opening registration, seams, weights and
   independent articulation, then fit joint motion against the reviewed dense
   target. The [profile-driven animal fitter](animal-skin-fit.md) exactly replays
   the boar and runs on a saved dog with a separate profile; the dog still fails
   its surface-quality gate. Fit error against an inferred target is not motion
   truth. Keep the rig, weights and bone lengths fixed during a motion trial;
   diagnose binding separately when skin shape fails.
6. **Assess contacts and finish locally.** Compare hoof/foot position through
   raw recovery, the original-topology candidate where used, and fitted skin
   against the *declared* floor.
   Preserve unknown contact when ground is not calibrated. The boar's first
   floor conflict occurs in raw ActionMesh recovery, and its local contact
   correction was rejected for worsening visible-sole fit. For coherent motion,
   use one bounded [agent-assisted pass](agent-assisted-finishing.md) on the
   existing rig, retaining the unedited candidate and any regressions.
7. **Package the right playback.** Keep a source-aligned one-shot distinct from
   an authored game cycle. For loops, check a complete stride and several
   repeated laps, including apparent support. For one-shots, check the opening,
   action and ending. A matching boundary pose does not prove planted feet.
8. **Verify and show the actual asset.** For bone-only delivery, inspect the
   original textured mesh, skin, driving joints/tracks and zero morph targets.
   Reimport into Blender and the target engine; compare native keys and
   between-key samples, then render actual engine playback. Show the AI video
   beside the exported character with its real skeleton, and review the
   opposite side. Motion, local deformation, contact, loop, engine parity and
   user visual acceptance receive separate decisions.

Each stage has a hash-bound input/output and a review or rejection reason. The
[animal runner](animal-workflow-runner.md) now records the saved boar baseline
and native mesh-input diagnostic as two distinct, resumable *imported* cases;
it does not run a new animal end to end. Its `ready` status means files exist,
not that the animation passed motion or contact review.

## Current selection and limits

- **Selected nonhuman reference:** the boar's original-mesh, 28-bone
  [source-aligned one-shot and separate game loop](reviews/boar-walk-repeatability.md)
  from video-only ActionMesh plus transfer. Godot playback is verified;
  planted-hoof contact is not.
- **Optional branch:** [ActionMesh video+mesh input](reviews/boar-actionmesh-mesh-input-ab.md)
  improves boar source-view silhouette and produces a verified skeletal
  diagnostic, while raw lower-leg strain and distal fit worsen. It has not
  replaced the selected boar loop.
- **Not locked as a general default:** mesh-input versus video-only recovery,
  an exact animal anatomy profile, source-ground or treadmill inference,
  contact correction, and unattended first-pass quality. The saved dog fit is
  a development regression, not held-out evidence. A new animal/video and
  predeclared criteria are required before promoting a shared route; see the
  [evaluation plan](reviews/animal-workflow-evaluation-plan.md).
