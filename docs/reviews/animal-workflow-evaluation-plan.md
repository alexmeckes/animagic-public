# Animal video-to-skeletal workflow evaluation

This is the evaluation plan for turning the successful boar experiment into a
repeatable nonhuman workflow. The [current operating workflow](../locked-animation-workflow.md)
sets the stage gates; this plan tests whether the route generalizes. The
[boar walk](boar-walk-repeatability.md) is a
**development case**: its regional correspondence, fit limits and cycle interval
were chosen after inspecting that animal. It demonstrates feasibility, not a
held-out first-pass success rate.

## Completed controls on the frozen boar

Both bounded controls were completed on the saved case. They kept the original
mesh, AI source video, masks, SkinTokens rig, video-only ActionMesh recovery,
dense target, fitted motion and both selected exports unchanged. Inputs and
outputs were hash-bound for each comparison:

1. **Native ActionMesh mesh input:** used the same source frames, original mesh,
   seed and inference settings, then compared direct original-topology motion
   with saved video-only recovery plus correspondence transfer. The review
   measured opening registration, hoof/rear-ankle shape, surface strain, source
   silhouette and opposing views. Native topology or texture retention alone
   did not establish better motion or a skeletal deliverable.
2. **Local hoof-contact fit:** started from the frozen 28-bone fit without another
   recovery run. It annotated candidate stance intervals and confidence by hoof,
   left hidden-side contact unknown, and compared inferred-floor penetration,
   source-visible sole fit, rear-ankle deformation and full-clip motion. No
   independent treadmill/belt speed or source-video ground plane was available.

Each trial has its own output directory and review. Preserve failures. Reject a
change that makes a hoof look better while damaging the action, source agreement,
skin shape or actual engine playback. Keep the source-aligned one-shot and the
authored gameplay cycle as separate artifacts.

The [first local hoof-support trial](boar-contact-local-fit.md) was rejected:
it reduced penetration against an inferred floor, but worsened visible-sole
agreement. The next trial must calibrate floor and in-place locomotion evidence
at the source/recovery stage before imposing contact during bone fitting. The
[stagewise floor audit](boar-source-floor-and-belt.md) shows the first mismatch
already appears in raw ActionMesh recovery, while actual video-floor and belt
calibration remain unavailable for this clip.

The [same-source ActionMesh mesh-input A/B](boar-actionmesh-mesh-input-ab.md)
completed. Native mesh input removed the correspondence-transfer step and raised
the fitted rig's source-view silhouette IoU from 0.797 to 0.915, but increased
raw lower-leg strain and distal fit error. Its separate textured, 28-bone GLB
passed Blender and Godot playback parity and was rendered in Godot beside the
frozen baseline. It remains a diagnostic branch pending a same-scale full-clip
hoof-trajectory and contact review plus a held-out animal/action A/B; the
selected gameplay walk was not replaced.

## First-pass generalization test

After making the anatomy-specific transfer and fit stages configurable and
freezing that implementation, use **three new character/video pairs** that
were not used to choose boar thresholds or repair the runner: a four-legged
steady gait with visible far-side challenges; an
asymmetric turn, hop or fall with distinct support and flight phases; and a
non-quadruped gait. Existing dog and spider experiments are useful regressions,
but they are development cases, not held-out evidence. A local asset inventory
on 2026-09-22 found no untouched animal/video pair suitable for a held-out
run. Choose and hash a new mesh and source clip, anatomy profile, and review
criteria before running new inference.

The [saved dog-trot replay](dog-reusable-animal-fit-regression.md) is a useful
cross-animal regression for the configurable joint fitter, with no code edit or
new GPU work. Its whole-surface quality gate still fails. Because this dog,
video and dense target were previously used for pipeline development, the replay
does not count as one of the three held-out first-pass cases.

Run each case once without case-specific code edits or manual pose corrections.
Record every stage as completed, rejected, skipped or awaiting review, including
input/output hashes, service/model versions, runtime and actual costs. Then allow
a separately recorded bounded agent finish. Report both first-pass and assisted
results, correction poses, elapsed finishing time and any new GPU work. A case
that needs an anatomy profile is still valid if the profile was declared before
viewing its output; per-case solver edits count against repeatability.

Keep the following results separate rather than averaging them into one score:

| Dimension | Minimum evidence |
| --- | --- |
| Source and recovery | Action/timing review, visibility by limb, two views of raw 4D, motion range and local strain. |
| Rig and deformation | Original mesh/texture and selected rig, early challenge poses, each distal region and connecting joint under independent bends. |
| Contacts and timing | Observed versus inferred support, floor calibration status, support drift, swing clearance, collisions, loop seam or one-shot ending. |
| Delivery | Skin, animated bone tracks, zero morphs for bone-only output; Blender and Godot native/subframe parity plus rendered playback of the actual export. |
| Practicality | First-pass completion and quality, human/agent intervention, compute time, spend and recoverability after an interrupted stage. |

Predeclare tolerances for each case from its source and target scale; do not copy
the boar's 2.28% fit or hoof-height figures into universal gates. A semantic
reviewer or TypeSafe judgment may flag source suitability and uncertainty, but
numeric geometry, artifact validity, persistent rejection and user acceptance
remain independent checks. Use the [animation review template](../templates/animation-review.md)
and [skeletal delivery checks](../skeletal-delivery.md) for each candidate.
