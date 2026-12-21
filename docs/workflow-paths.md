# Two animation workflow paths

## Choose tools by anatomy and motion source

| Target / source | Motion route | Rig and finishing |
| --- | --- | --- |
| Human or humanoid character performing human motion | Prefer the saved human-first route: reviewed human video → SAM-Body4D → transfer to target proportions. A stylized target can use a normally proportioned human motion source. | Reuse the character rig, including SkinTokens where selected; qualify a new rig separately. Apply bounded agent finishing, then actual export/engine checks. |
| Animal or other nonhuman articulated character | ActionMesh is an experimental surface-motion source. Review raw shape and action before original-mesh motion and rig fitting. The selected boar route uses video-only recovery plus dense transfer; native video+mesh input is an optional controlled branch that can bypass transfer after topology and strain checks. When recovery is poor but visible poses are usable, assisted source-landmark fitting on the existing rig is an exercised alternative, as in the spider. | Retain the original mesh and selected SkinTokens rig; check anatomy-specific chains and skin weights. Finish local motion defects on that rig. ActionMesh surface output alone is not skeletal delivery. |
| Either, with a suitable complete 3D action already available | Direct retargeting avoids video reconstruction; require compatible anatomy and explicit mapping. | Same rig, finishing and delivery checks. The implemented `retarget-run` is narrower than arbitrary-action retargeting. |

The [fresh boar walk](reviews/boar-walk-repeatability.md) exercises the
nonhuman path end to end on one new animal: video-only ActionMesh motion,
original-topology transfer, 28-bone SkinTokens fit, and actual skeletal Godot
playback. Its [saved-case runner](animal-workflow-runner.md) now records stage
inputs, outputs and open reviews for safe resumption. Boar-specific anatomical
transfer and skeletal export remain experimental scripts. A
[configurable SkinTokens fit](animal-skin-fit.md) exactly reproduces the boar
joint stage, but is untested on fresh animal inputs. The runner does not yet
make a new animal one-command automatic. The
[native ActionMesh mesh-input A/B](reviews/boar-actionmesh-mesh-input-ab.md)
improves source-view fit and yields a second engine-verified skeletal diagnostic,
while contact and raw lower-leg strain remain open. The
[evaluation plan](reviews/animal-workflow-evaluation-plan.md) separates boar
development trials from future first-pass tests on fresh characters.

This is agent-selected routing, not an automatic anatomy classifier or a single
universal command. The human route has the stronger saved suite reference;
nonhuman reconstruction remains more case-dependent and assisted. Arbitrary
deformable objects do not yet have a generally validated game-animation route.
SkinTokens supplies the target rig/binding, while SAM-Body4D or ActionMesh supplies
motion evidence; these are different stages. Neither motion model replaces final
original-mesh skeletal export and review.
The concise [current workflow contract](locked-animation-workflow.md) defines
the shared stage order and stop gates without promoting either animal recovery
branch as a general default.

## Shared finishing policy

Both routes now include [agent-assisted finishing](agent-assisted-finishing.md)
for coherent candidates with localized defects. Automated recovery provides the
starting motion; the agent can finish feet, contacts, transitions and endings
on the existing rig before actual-export checks. Report this assistance explicitly.
This is an operating policy, not a new automated CLI implementation.

**Recommended humanoid AI-video route (user-endorsed 2026-09-15):
[human-first video to game animation](human-first-game-animation.md).** The saved
SAM-Body4D → Salvage transfer → bounded smoothing → Godot suite is the practical
starting point for further humanoid AI-video work, including walk/run/jump/use. This is an
agent-operated workflow, with contact failures retained; it is not a new generic
`concept` CLI route. The two architectural paths below remain complementary.

**Active direction (2026-09-13): [motion first, then character adaptation, then
skinning qualification](motion-first-direction.md).** User-approved course change:
stop extending the rejected opening-pose blends; isolate motion on a mannequin
and use a known 3D action through the same transfer stage. Historical experiments
below are evidence, not the current priority.

Animagic has two complementary development paths. Both need a usable character
rig, explicit motion provenance, and checks on the delivered animated mesh.
The distinction is **where complete motion comes from**.

Both paths use the [skeletal delivery checks](skeletal-delivery.md) when the
requested output is bone-driven: declare representation, test difficult poses on
the target rig early, measure motion and local shape independently, and validate
the actual exported skin between keys in the engine. Dense/morph recovery remains
a distinct reference stage until skeletal conversion is reviewed.

The [fresh dog turning-hop test](reviews/dog-actionmesh-turn-hop.md) was stopped
at recovery: a coherent source turns, but the raw ActionMesh surface stretches
apart. Dense transfer and skeletal fitting were skipped. Keep this failure as a
rotation/correspondence diagnostic; it does not implicate the cached skin weights.

The [Stage I overlap test](reviews/dog-turn-hop-stage1-overlap.md) returns the
current investigation to upstream ActionMesh recovery while keeping SkinTokens
for final delivery. Exact replay controls isolate a window-policy change: some
stretch decreases, but the jump remains broken and ending movement increases.
Inspect independent shapes before tracking and rig transfer; this rejected
single-case candidate does not change shared defaults.

The [direct-pose follow-up](reviews/dog-turn-hop-direct-shapes.md) obtains much
cleaner jump and crouch shapes from ActionMesh's own single-image Stage 0 model,
using the same conditioned images and spatial decoder. This is useful evidence
for improving temporal pose prediction, not a replacement animation workflow:
independent poses still need compatible identity/coordinates, temporal motion,
tracking and eventual SkinTokens delivery qualification.

The [controlled rotation follow-up](reviews/dog-actionmesh-rotation-control.md)
finds a different failure: clean known inputs retain their shape while recovery
largely ignores a 150-degree turn. Shape stability cannot qualify motion fidelity.
The original tearing remains unresolved; the known-turn composition is an oracle
test, not an automatic recovery path.

The [image-estimated heading trial](reviews/dog-actionmesh-heading-tracker.md)
then recovers that turn from the combined input and original static model,
without either oracle dependency. It supports separating global heading from
local articulation, while leaving local paw drift and AI-hop tearing unresolved.
It remains a fixed-camera, upright, same-renderer diagnostic rather than a shared
production default.

The [unchanged estimator on the existing AI hop](reviews/dog-ai-hop-heading.md)
fails during flight, selecting rear-facing templates despite visible chest/front.
Keep heading rejected independently of raw surface rejection; a plausible final
direction cannot waive the wrong turn path or justify another GPU recovery.

The [torso-only feature follow-up](reviews/dog-torso-heading.md) emits no match for
the wrong flight views but recovers only 8 of 31 AI headings and loses control
coverage. It is a rejected replacement with useful abstention evidence, not an
animation repair. Anatomical front-chest/torso observations remain a missing step.

## Standard actions: direct 3D retargeting

Intended workflow:

1. Prepare and qualify a character rig once: joints, axes, skinning and independent poses.
2. Select a complete 3D action such as idle, walk, run or jump.
3. Retarget that action to the character's skeleton and proportions.
4. Adapt foot placement, body clearance, root motion and playback boundaries.
5. Validate deformation, contacts, loop/ending, export and target-engine playback.
6. Reuse the qualified rig for the rest of the animation suite.

This is the direct path when a suitable complete 3D action is supplied. A complete source
motion already contains both sides of the body and their coordination. The system
can transfer it without estimating hidden limbs from a single camera.

The current implementation accepts a **supplied periodic action**, not an action
name or arbitrary one-shot jump. Automatic action selection, robust general
retarget calibration, contact adaptation and suite orchestration are still planned.
One qualified rig plus several convincing actions is the next milestone; only a
single direct run has been tested on the current deckhand, and its rig is unqualified.

## AI-video actions: video-driven reconstruction

For human/humanoid video actions, start with the
[recommended human-first workflow](human-first-game-animation.md):
review the source human action, recover and inspect SAM-Body4D motion, transfer it
to the existing rig, and validate the actual character export and playback. The
four-action Salvage suite exercises this path; source phases, rig mapping and
contact adaptation are not universally automated. The following `concept`
implementations are older or alternative routes, not the SAM suite's execution.

The existing `concept` runner generates a character video, tracks visible points,
recovers motion and exports skeletal or vertex-cache candidates. Its GPU services
include CoTracker and optional R-DMesh reconstruction; SkinTokens can rig the
character during preparation.

An explicit [MoCapAnything route](mocapanything-pipeline.md) is now integrated as
`concept --motion mocapanything`: paired reference/camera preparation, float32
video-to-joint inference, selectable rotation decoding and diagnostic skeletal
export. Saved intermediates support inference-free decoder/export retries. The
local GPU route reproduces the Salvage experiment; it does not yet provide an
automatic RunPod motion deployment or an accepted fall animation.

This path remains useful to investigate actions with no suitable complete 3D
source. Its difficult cases include hidden limbs, ambiguous depth, inconsistent
identity/cameras and generated-video timing. Good projected alignment does not
establish correct 3D motion. Cyclic completion is a separate opt-in experiment,
with action-specific assumptions and retained failures.

## What the recent successful-looking run actually used

| Component | Direct Salvage experiment |
| --- | --- |
| Character | Existing deckhand surface and texture preserved |
| Skeleton | Explicit character-specific 23-bone setup with revised pivots |
| Skinning | Local Blender bone heat, explicit small-island fill, one anatomical weight correction |
| Motion | Saved independent Soldier Run transferred directly |
| Computation | Local Python and Blender; no new remote motion job |
| SkinTokens | Not used for the new rig/bind |
| Generated video / GPU tracking / R-DMesh | Not used |
| Result | More convincing arm swing and coordination; deformation and temporal checks still fail |

The user responded positively to the improved running action. That is not approval
of every rig, deformation, loop or engine check. The [experiment report](salvage-direct-run.md)
retains the failures and exact artifact references. This supports investigating the
direct path; it does not establish reliable automatic rigging, first-attempt success,
or cross-character generalization.

SkinTokens and direct retargeting are not mutually exclusive architectural choices:
a SkinTokens-produced rig could become an input **after qualification and explicit
mapping/calibration**. That combination was not tested here. Rig generation and
motion generation should have separate contracts and evidence.

## Using the direct path today

```sh
animagic retarget-run RIG_DATA SOURCE_MOTION MAPPING OUT --fps 60 --cycles 2
```

This local command creates a new output directory containing `motion.npz`,
`motion.bvh`, the intermediate exemplar, and hashed protocol/retarget reports.
It does not generate source motion, call a rigging service, repair a rig, export
a GLB, or confer quality acceptance. Blender export and shared checks are separate
stages; the direct experiment demonstrates that assembly. `concept` still runs
the reconstruction path and has no automatic direct-action switch.

Inputs:

- `RIG_DATA`: Animagic's prepared rig NPZ, with an identity target armature transform.
- `SOURCE_MOTION`: evaluated source motion NPZ containing `R` (frame × bone × 3 × 3
  world-delta rotations), `P` (frame × bone × 3 joint positions), `heads`, `names`,
  `fps`, and `period_frames`. The current sampler needs a full cycle plus an
  interpolation neighbor. An arbitrary GLB is not this cache format.
- `MAPPING`: explicit source/target bone and segment correspondence, heading
  landmarks, and geometric sole selection. See
  [the experimental deckhand mapping](../profiles/salvage-direct-soldier-run.json).
  The current retarget helper uses the first four segment entries for leg-scale
  calibration; preserve that layout. This profile is specific to its source and rig.
- `OUT`: a new directory; existing directories are not overwritten.

The current transfer preserves target bone lengths and source segment directions,
resamples the declared cycle, and applies one constant sole registration. It does
not solve target-specific contacts or guarantee smooth intermediate motion.
Its matching closure pose is evidence about endpoints, not proof of a smooth loop.

Large source assets, caches, GLBs, Blender files and videos in `runs/` and
`experiments/out/` are ignored local artifacts. A fresh clone has code, profiles,
tests and reports, but requires those source inputs to reproduce the experiment.
Acquire source motions with appropriate provenance and usage rights; no new asset
library or redistribution policy is implemented in this change.

## Shared acceptance and next milestone

Both paths follow the [animation workflow](animation-workflow.md). Numeric checks,
visual assessment and user acceptance remain distinct. A failed rig or deformation
check cannot become approved because the action looks better; diagnostic artifacts
remain available without becoming final exports.

Next milestone: **one reusable, qualified character rig producing multiple actions**.
For the current character, first freeze the direct run and repair the demonstrated
lower-body binding/geometry failure. Then test independent articulation poses and
additional source actions without per-action weight changes. Only after that should
we assess automatic action selection, broader rig mapping and cross-character reuse.
No production default was switched by documenting these paths.

## Experimental authored motion conditioned on video

The [authored-motion runner](authored-motion.md) makes the recent jump approach a
reusable local command. Complete coordination comes from an explicit reviewed
recipe; bounded video fitting adjusts its parameters. It is an experimental
alternative within video-driven work, not automatic arbitrary-video inference.
It reuses the pinned rig, writes diagnostic NPZ/BVH and the shared review status,
and leaves Blender/engine qualification to the existing subsequent stages.

The [integration test](reviews/salvage-authored-workflow.md) reproduces the corrected
jump and catches lost heading on full skinned vertices. Manual phases, source
observations, anatomy/camera setup and residual support/deformation failures remain
explicit. No new SkinTokens, fal or GPU service runs in this command.

A nonhuman [ActionMesh surface-reconstruction experiment](reviews/raccoon-actionmesh.md)
is also available: recognizable raw raccoon walking motion, but paw deformation
remains unresolved. Its morph-target GLB is an inspection artifact, not a
replacement for the original rig or an accepted game-animation path.

The [Sol landmark transfer trial](reviews/raccoon-actionmesh-landmarks.md) adds an
experimental bridge from saved ActionMesh surfaces to the original nonhuman rig.
It has been exercised on this raccoon; paw fitting/contact and generalization
remain unqualified.

A [dense surface-transfer hybrid](reviews/raccoon-actionmesh-dense.md) retains the
original raccoon geometry and texture while transferring recovered motion without
bones. Numeric deformation bounds pass; motion/contact and generalization remain
experimental. Preserve failed seam-connectivity trials alongside it.

The [dense raccoon paw-shape test](reviews/raccoon-actionmesh-dense-paws.md)
separates distal shape from motion: exact rigid paws preserve stride but increase
front-ankle strain and retain poor orientations. Keep that failed trial; fit
attachment and orientation together before claiming a paw repair.

The [phase-guided paw/ankle follow-up](reviews/raccoon-actionmesh-paw-orientation.md)
shows why swing and support appearance need separate treatment. Confirm image-to-rig
side identity; some downward paws are legitimate source swing poses. Broader collar
strain can improve while a small ankle region still fails, so retain both gates.

A [fresh dog/trot test](reviews/dog-actionmesh.md) exercises the same dense transfer
on a newly generated animal and source video with one new ActionMesh inference.
The bounded distortion/stride gates and native Blender export parity pass, with
recognizable motion on the original textured mesh. Uneven paw angles and a raw
recovery tail kink remain. Reviewed anatomical registration is still required;
this is a promising morph-animation diagnostic, not a qualified rig, contact or
loop workflow, and it does not promote the failed raccoon paw correction.

The [SkinTokens dog skeletal conversion](reviews/dog-skintokens-dense-fit.md)
generates both skeleton and weights from the original unrigged dog, then fits
that fixed rig to the saved dense animation. The export has a real 31-joint skin
and no morph targets, but surface/front-paw fidelity gates fail and tucked front
paws visibly crumple. Preserve the dense motion as the reference; export parity
alone does not qualify the skeleton/skin or promote this conversion.

The [dog paw binding repair](reviews/dog-skintokens-paw-binding.md) demonstrates
why binding checks belong before motion fitting: a front paw was partly attached
to a hind-foot bone. Isolated limb probes expose the error; anatomical filtering
plus a same-budget refit improves paw shape while retaining the SkinTokens
skeleton. Whole fidelity still fails, so keep this targeted repair separate from
production rig acceptance.

The [harder dog jump test](reviews/dog-actionmesh-jump.md) keeps the repaired
SkinTokens binding fixed on a new action. The jump is recognizable and export
parity passes, but skeletal surface/paw fidelity gates fail. Preserve this as a
held-out-action skin diagnostic, not a promoted solver or qualified animation.

The [front-paw diagnosis](reviews/dog-jump-front-paw-diagnosis.md) preserves two rejected repairs: a small
weight-only change and a motion fit that improves orientation but pinches the
paws. Paw trajectory checks must not waive deformation or source-orientation errors.

The [firmer-paw and bounded-fit follow-up](reviews/dog-bounded-paw-repair.md) reduces toe curl and paw
position error, but shifts deformation into the wrist transition. It remains a
separate diagnostic candidate; no defaults or original assets were replaced.

The [fresh dog play-bow](reviews/dog-actionmesh-bow.md) exercises the same animal
ActionMesh/dense/frozen-SkinTokens path on another action with prospective TypeSafe
retrieval. Source support rejection happened before GPU; the resulting rig
reproduces the bow but still fails paw/surface fidelity. Separate wrist-transition
shape from tracking and retrieval relevance from proven improvement over search.

The [new beagle hurdle-leap test](reviews/dog-actionmesh-hurdle.md) stops earlier:
end-frame conditioning corrects the source's forward crossing on one revision,
but ActionMesh severely elongates the torso after2.67seconds. Original-mesh transfer
and SkinTokens fitting did not run. Retain source travel separately and investigate
root-relative conditioning/temporal-window behavior before another recovery run;
this is an upstream shape failure, not a skin-binding diagnosis.

The [centering follow-up](reviews/dog-actionmesh-hurdle-centering.md) keeps that
source and model settings, translates the masked inputs, and saves inverse image
offsets. It removes the gross torso elongation in one completed recovery, with paw
distortion and physical trajectory still unresolved. Retain it as an experimental
preprocessing option before ActionMesh, not a completed rig or general default.

The [pre-jump follow-up](reviews/dog-actionmesh-hurdle-prejump.md) records the user's
rejection of its crouch. A tighter shared crop corrects much of the front-leg
pairing error, but elbow folding and later foot/tail shape remain unfinished.
Keep phase-specific source agreement ahead of rig transfer and distinguish
better input framing from a complete animal motion model.

The [frozen-motion decoder comparison](reviews/dog-actionmesh-hurdle-decoder.md)
reproduces the prior raw mesh exactly and changes only decoder stride using saved
motion latents and anchor. More overlap improves middle-section tail/hind geometry
but restores damaged geometry at the final handoff and adds a larger transition.
Record actual window ownership: upstream keeps the first decoded mesh for an
overlap instead of blending it. Keep the checkpoint, review boundary motion and
local shape together, and reject the complete animation despite regional gains.

The [refreshed-anchor test](reviews/dog-actionmesh-hurdle-reanchor.md) reuses the
same saved motion and changes overlap ownership. It fails: the newer anchor is
also distorted, and the smoother final handoff carries bad tail/paw shape.
Do not equate newer predictions with cleaner geometry or continuity with anatomy.
Preserve this rejection; further repair needs evidence for local shape/anatomical
preservation and source fidelity, rather than another window-policy sweep.

The [local shape-preservation trial](reviews/dog-actionmesh-hurdle-shape.md) restores
paw bulk and reduces collapsed tail geometry with a fixed CPU fit after decoding.
Its independent bent-shape control also exposes clean-input bias. The ending tail
pose, crouch and temporal handoff remain wrong: lower strain is not correct motion.
Keep shape and pose qualification separate, measure displacement from recovery,
and retain soft-constraint/convergence limits before any default promotion.

The [shape-preserved original-mesh transfer](reviews/dog-actionmesh-hurdle-shape-transfer.md)
keeps the endorsed recovery frozen and transfers it onto the original textured
dog with dense morph targets. Re-register each changed recovery anchor; verify
original geometry/UVs, texture bytes and exported motion at keys and subframes.
This passes those technical checks while retaining tail-pose and contact limits;
it does not validate a skeleton, SkinTokens or target-engine playback.

The [front-paw bend diagnostic](reviews/dog-actionmesh-hurdle-front-paw-bend.md)
traces excessive landing curl through recovery into the original-mesh transfer.
A center-preserving paw rotation limit reduces curl but leaves a sharper wrist
crease and fails its displacement bound. Preserve that rejection; fit the wrist
attachment, paw orientation and lower leg together instead of approving a
rotation metric while the connecting surface remains wrong.

The [coupled front-leg repair](reviews/dog-actionmesh-hurdle-coupled-front-leg.md)
relieves the landing paw over-bend by fitting its wrist connection through the
elbow, retaining the original seam constraints and bounding displacement. Scope
the repair to the reviewed phase: the delivered result changes only three landing
poses and preserves the earlier action exactly. Record local strain tradeoffs and
keep this surface repair distinct from bone-rig, contact and engine qualification.

The [AI-video-to-asset showcase](reviews/dog-actionmesh-hurdle-showcase.md) presents
the actual source followed by a textured mesh and orbiting real topology. State
the delivered representation explicitly: morph targets, bone rigs and verified
game-engine playback are separate claims requiring separate evidence.

The [repaired hurdle skeletal conversion](reviews/dog-actionmesh-hurdle-skeleton.md)
fits the existing 31-joint SkinTokens rig to the repaired dense target and shows
its actual animated joint hierarchy. The bone-only asset passes Blender and
headless Godot serialization checks, but still fails surface fidelity. A longer
fit worsens paw shape despite reducing surface distance, so preserve the less
distorted first fit. Inspect engine interpolation between native keys; denser
export sampling is a packaging fix, not improved recovery or contact quality.

See the [rejected turning-hop shape repair](reviews/dog-turn-hop-shape.md):
lower strain does not qualify the recovered shape or action.

The [decoder-boundary shape trial](reviews/dog-turn-hop-constrained.md) is also
rejected: applying the same repair before anchor reuse does not materially help.

The [independent latent-shape diagnosis](reviews/dog-turn-hop-latent-shapes.md)
avoids late ribbon deformation by bypassing temporal vertex tracking, but the
jump still contains broken limbs and noisy geometry. Preserve the distinction
between a useful spatial diagnostic and accepted motion on a clean rig.

The [surface-guided tracking correction](reviews/dog-turn-hop-surface-guided.md)
is rejected: stretching improves while target coverage and pose remain wrong.
Use bidirectional surface checks and retain local correspondence uncertainty.

The [sequential tracking follow-up](reviews/dog-turn-hop-sequential.md) materially
improves the finish but misses jump/landing articulation. Retain the better
diagnostic with phase-specific rejection; do not promote it to game delivery.

The [four-step motion-seed trial](reviews/dog-turn-hop-motion-seed.md) improves
the first paw lift but reintroduces decoder distortion and misses the landing.
Its replay controls pass while action review fails. Compare predictions with
refined outputs, and preserve this negative result rather than promoting a
longer rollout or transferring its smoother-looking wrong pose.

The [anatomical recovery follow-up](reviews/dog-turn-hop-structure.md) instead
fits the existing SkinTokens rig to agent-reviewed source landmarks and weak
body-relative spatial clues. It yields an improved real skeletal diagnostic,
with landing and local skin failures retained. This is an annotated feasibility
path, not yet an automatic landmark workflow or a qualified game animation.

The next [SkinTokens calibration trial](reviews/dog-skintokens-calibration.md)
preserves that skeleton and optimizes its static binding across independent
articulation poses. Relative deformation improves, while the hop refit still
fails. Follow the [calibration stage](skintokens-rig-calibration.md) before motion
fitting, preserving separate binding and motion decisions. No replacement rig or
shared solver/postprocessor default is introduced.

The [known-pose crouch control](reviews/dog-crouch-control.md) then separates an
incorrect front-elbow range from ambiguous internal leg bends. Six ideal 2D limb
observations substantially improve recovery on the same SkinTokens rig, but this
does not supply those observations from AI video. The range-only real-hop replay
remains rejected. Keep exact synthetic evidence distinct from recovered motion.
