# Animation workflow

For the current stage order and anatomy-specific route selection, start with
the concise [locked workflow contract](locked-animation-workflow.md). Its
quality gates are locked; the choice between experimental animal recovery
methods is not.

**Current finishing policy (2026-09-20):
[agent-assisted finishing](agent-assisted-finishing.md).** Once motion and the
rig are coherent, use a bounded agent pass to correct local defects, then verify
the actual export. Do not make fully automatic tracking a prerequisite for a
useful assisted animation. This applies across the routes below and supersedes
historical next-step suggestions to keep researching trackers for local defects.

**Saved humanoid path (user-endorsed 2026-09-15):
[human-first video to game animation](human-first-game-animation.md).** Use that
runbook for human/humanoid AI-video work and the gates below for qualification. The
smoothed Salvage suite is a reference result, with contact limitations retained.

**Active direction (2026-09-13): [motion first, then character adaptation, then
skinning qualification](motion-first-direction.md).** User-approved course change:
stop extending the rejected opening-pose blends; isolate motion on a mannequin
and use a known 3D action through the same transfer stage. Historical experiments
below are evidence, not the current priority.

This is the working process for new animations and repairs. It consolidates the
Salvage, goat, raccoon and reference-animation experiments. Use an
[animation review record](templates/animation-review.md) alongside each candidate.
The [experiment index](automated-workflow-next.md) retains the supporting history.

For bone-driven game assets, apply the [skeletal delivery checks](skeletal-delivery.md)
from the first promising recovered motion through final export. The acceptance
target is the actual skinned character driven by its exported bones. Dense mesh
animation remains a separate motion reference until skeletal transfer is checked.

For a video-driven animal gait, establish the support convention before a
contact-constrained bone fit: whether the source is in place or translating,
what image evidence supports each stance interval, and whether the proposed
floor is calibrated or inferred from the rest mesh. Compare hoof height in the
recovered/dense target against that floor. The
[boar local-contact trial](reviews/boar-contact-local-fit.md) showed a conflict:
raising fitted hooves reduced penetration against an inferred floor but
worsened source-visible sole agreement. Preserve both measurements and resolve
source alignment/ground assumptions before another post-fit floor correction.
The [boar source-floor audit](reviews/boar-source-floor-and-belt.md) localizes
that case's first z=0 conflict to raw ActionMesh recovery and records a
prefit stagewise check.

The [fresh turning-hop test](reviews/dog-actionmesh-turn-hop.md) exercises this
stop rule: reject visibly broken raw recovery before fitting the original rig.
Inspect opposing views and local strain tails; a near-unity median can hide large
surface failures. Record prompt deviations and distinguish a suspected turning
correspondence problem from a demonstrated cause.

The [Stage I overlap trial](reviews/dog-turn-hop-stage1-overlap.md) returns the
active dog-hop investigation to ActionMesh recovery, with SkinTokens retained for
eventual delivery. Distinguish pose-generation overlap from mesh-decoder overlap;
inspect independent shapes and tracked surfaces separately before another rig
fit. Replay unchanged stages as controls, and disclose noise/context changes
introduced by a different window policy. This candidate reduces some stretching
but retains the broken jump and late ribbons while worsening held-ending motion;
it is rejected and not a promoted default.

The [direct-pose diagnostic](reviews/dog-turn-hop-direct-shapes.md) compares fixed
jump/landing images through single-image Stage 0 and saved temporal Stage I shape
readouts. Keep the conditioned images and spatial decoder fixed, replay the
opening, and separate coherent anatomy from correct action pose. Independent
per-frame reconstructions are not a motion sequence or a rigged deliverable. Here
the direct jump/crouch reconstructions are much cleaner, supporting further work
on temporal prediction/conditioning. Qualify shared scale, orientation and identity
before using independently generated poses as motion constraints; do not assume
their latents or vertex identities are interchangeable.

The [clean-pose constraint trial](reviews/dog-turn-hop-pose-anchor.md) tests that
compatibility explicitly. Preserve the original pose, record any inferred
alignment, and require an encode/decode shape check before conditioning motion
on it. Judge unsupplied neighboring frames separately from the supplied pose,
and replay the tracked-mesh decoder as its own control. Here conversion passes,
but hard insertion worsens neighboring shapes and tracked deformation; the
candidate is rejected. Static shape quality does not establish temporal
compatibility, and lower ending movement cannot waive stretched or collapsed
surfaces. Keep execution failures and bounded technical retries in the record.

The [soft latent-guidance trial](reviews/dog-turn-hop-soft-latent.md) tests a
bounded refinement between StageI prediction and StageII mesh decoding. Freeze
weights and surrounding latents, replay the original decoder, and verify gradients
before fitting. Keep the supplied shape target separate from unsupplied pose
checks, and evaluate full-mesh deformation outside the fitting samples. A better
fit to an inferred independent shape does not prove source action, anatomy or
heading. Here the controls pass and extreme-edge counts improve modestly, but broad
stretched sheets and broken anatomy persist; the candidate is rejected. Keep
metric improvement separate from motion acceptance. This experiment is not a
shared default or a new SkinTokens delivery.

The [direct spatial-guidance trial](reviews/dog-turn-hop-spatial-guidance.md)
optimizes existing temporal latents through the spatial shape decoder using four
aligned independent shape priors. Review the extracted shapes before deciding
whether to test tracking. Separate fit-target agreement from observed anatomy;
independent targets infer hidden limbs and alignment. Preserve surrounding latent
bytes, decoder controls and full-sequence collateral checks. This trial lowered
field loss but increased surface fragmentation; all four shapes failed the gate,
so tracking was skipped. Inspect extracted geometry, not just query loss, before
reusing refined latents. The trial is rejected and is not a default or a qualified
SkinTokens delivery.

The [fixed-latent decoder control](reviews/dog-turn-hop-decoder-control.md)
finds identical shapes with standard float16 attention and no useful repair at
float32, while the clean direct-pose control stays coherent. This supports further
work on temporal shape prediction rather than a precision default change. Keep
extraction-boundary failures separate: the raw uniform-grid DiffDMC control adds
a domain box; a posthoc marching-cubes readout of the saved field is supporting
coarse-grid evidence, not an isolated production-extraction validation. Preserve
technical recovery attempts and do not count static shape checks as animation.

The [paired-motion predictor pilot](reviews/dog-predictor-adapter.md) requires
canonical surface identities through time, an encode/decode geometry gate before
training, and independent visual review after sampling. Verify coordinate units
before interpreting a roundtrip failure: the vendored TripoSG depth9 readout maps
a 504-cell grid with a 512 denominator. Its analytic coordinate correction passes
the known-pose gate without changing latent supervision. Preserve the initial
failure, validate readout math independently, and reuse completed encodes. Keep
any adapter experiment opt-in with frozen original weights, exact replay/zero
controls, bounded updates and unchanged baseline comparison conventions. A camera
holdout of the same motion does not demonstrate unseen-motion generalization.
Here loss improves 3.77%, but the raw AI-hop geometry remains broken; reject the
adapter before tracking or rig fitting. Retain the coordinate/data controls, not
the learned adapter as a production default.

The [known-motion rotation control](reviews/dog-actionmesh-rotation-control.md)
does not reproduce that tearing: both turning inputs instead recover almost no
global rotation. Require heading/action agreement as well as low strain. A
known-turn composition demonstrates a possible separation of global motion and
articulation, but uses ground-truth yaw and a separate no-turn source; it does
not establish automatic heading recovery or explain the original tearing.

The [image-heading follow-up](reviews/dog-actionmesh-heading-tracker.md) restores
that control's turn from combined-video pixels and the original static model,
without known yaw or a separate no-turn clip. Keep global heading and local
articulation explicit: rigid composition preserves every existing paw defect.
This same-renderer, fixed-camera, upright control does not validate AI-video
appearance changes or repair the rejected hop, and is not a promoted default.

The [frozen tracker on the AI hop](reviews/dog-ai-hop-heading.md) fails: articulated
head/limb motion makes static templates select a rear view while the source shows
the chest. Check the complete heading path, front/back visibility and held-ending
drift, not just the final facing. A positive candidate-score gap cannot approve a
poor absolute match. Preserve this failure before testing pose-aware heading.

The [torso-feature trial](reviews/dog-torso-heading.md) withholds the wrong flight
estimates but leaves most AI frames unresolved and regresses on the known control.
Measure coverage alongside accepted-frame error. A region selected from skin
weights is not complete anatomical evidence: inspect front-chest coverage as well
as side/back coverage. Missing observations must stay explicit; abstention alone
does not qualify a recovered motion or justify promoting the replacement tracker.

The [fresh game-action suite](reviews/salvage-game-action-suite.md) tests walk/run
loops, jump in place and a fixed console interaction on the original Salvage rig.
Keep raw recovery, full transfer and game packaging separate. Verify original
loop-boundary mismatch before closing the cycle, then check actual repeated
engine playback and every action in the combined export. Explicitly test time
zero: this suite caught a one-frame GLB export offset. Source-like movement does
not qualify ground contact or target hand/prop contact, and a passing export does
not qualify the motion. The suite remains diagnostic; its numerical results do
not promote solver defaults.

The [suite smoothing trial](reviews/salvage-game-suite-smoothing.md) separates
pose edits from interpolation. Bounded smoothing can still damage a fast gesture
or ground contact; preserve rejected fits and test key-preserving interpolation
as a separate fallback. Measure matched actual-engine temporal changes, floor
and crossings, and report small regressions even when playback is smoother.

The objective is a believable action on the intended character, with evidence
for its motion, deformation and delivered playback. Good 2D alignment alone
does not establish good 3D motion. Keep source fidelity, plausibility and visual
quality visible as separate results; a better score can hide a worse animation.

The [SAM-Body4D trial](reviews/sam-body4d.md) shows why the coordinate contract
belongs before posture judgments or target transfer. Retain model camera-space
predictions, the source camera's axes/extrinsics and any assumption that an AI
video preserves that camera. Camera-up is not world-up: applying the recorded
30-degree source camera explains much of this fall's apparent opening tilt, but
does not fix out-of-plane arms or the landing. Compare both views, preserve
residual failures, and distinguish enabled completion from actual completion
calls. Successful inference and constant body shape do not qualify motion.

The [SAM known-pose calibration](reviews/sam-body4d-calibration.md) reproduces
limb/torso errors on exact Salvage renders despite approximately 99% mask overlap.
Check camera intrinsics separately from camera/world rotation: the inferred focal
length is 29–35% low, while a global rotation cannot remove the reach's arm errors.
Preserve exact render cameras for input-conditioning tests, withhold pose truth
from inference, and measure articulated residuals after any diagnostic rigid fit.
Do not infer a skinning problem from pose errors already present upstream. The
proposed exact-intrinsics ablation remains a bounded follow-up. The user instead
selected a [fresh human-first fall](reviews/human-first-fall.md) as the current
practical route test. Preserve the calibration evidence and keep the human motion
review ahead of Salvage transfer; a new clip cannot isolate proportions alone.

The [clip-wide camera trial](reviews/human-fall-camera.md) demonstrates a concrete
offline-path failure: estimating intrinsics separately for each batch introduces
large depth jumps on this fixed-camera source. Record the camera policy and matrix
per batch; use the explicit clip-camera option for this candidate and preserve
both the raw baseline and whole-sequence jump checks. Its successful camera
diagnostic does not qualify contacts, temporal body poses or moving-camera cases.

The [post-recovery support trial](reviews/human-fall-support.md) separates
translation jitter from articulated pose error. A bounded root filter can reduce
position pops while preserving poses and source outline agreement, but does not
repair hands or feet. Check actual contact phases (feet can lift during a fall),
use fixed surface patches with explicit validity intervals, and distinguish an
inferred diagnostic floor from independently calibrated ground. Preserve support
contradictions and small regressions instead of forcing all limbs onto that plane.

Use a simple action on the active character to localize failures before escalating
to a complex one. The [walk-first test](reviews/salvage-walk-first.md) still fails
posture and per-foot support, showing that a tumble is not required to expose
the reconstruction problem. Do not progress automatically from walk to fall when
walking fails. Keep the failed walk as a regression case, and use known rendered
motion to separate inferred joints, rotation decoding and binding. In-place
walking needs an explicit belt model before contact-speed claims.
The [exact starting-pose test](reviews/salvage-neutral-recovery.md) separates
image-inferred joint error from geometric decoding: known neutral joints recover
the mesh exactly, while an unchanged reference image still yields a slump.
Check constant-input output drift and per-bone orientation as well as joint
positions; inherited head orientation can be wrong despite a modest centerline
tilt. A neutral oracle pass validates that case, not noisy or dynamic recovery.
The [phase-limited opening reference](opening-pose.md) adds an optional integrated
stage and actual-export opening check. A corrected frame zero can still drift
immediately; measure the full declared starting interval. When the source has a
known static opening, anchor that interval explicitly and release the reference
before the action. This is a phase prior, not a universal reference-bias fix.
Inspect the transition separately: blending the entire body can suppress the
first step even when the opening and ending pass. A passing opening must never
approve the unchanged failed landing or bypass shared source/contact checks.
The [fixed reference-bias test](reviews/salvage-reference-consistency.md) nearly
restores neutral but worsens reaching/prone mesh fidelity despite lower average
joint error. Calibrate on neutral-only observations, keep other poses excluded,
and measure orientation and surfaces before promoting a correction. A fixed
joint offset can preserve raw motion differences while distorting decoded rotation;
neutral success is not evidence that the error is pose independent.
The [walk head-stability test](reviews/salvage-walk-head-stability.md) reduces
unwanted head rotation by using visible source tilt and a neutral prior for
unobserved orientation axes. Separate leaf-joint orientation evidence from short
parent-segment directions. Scope steady-facing priors to the reviewed action;
they must not erase intentional turns, nods or falls. Review translation,
orientation, source agreement and neck deformation separately.

The [walk arm-swing trials](reviews/salvage-walk-arm-swing.md) lower outward arms
but expose body intersection and incomplete hidden-side swing. Hand image
alignment alone does not establish arm depth. Check actual character clearance
when introducing relaxed arm priors, and separate visible phases from complete
motion coverage: fitting only a far hand's forward appearances can leave it
permanently forward. Preserve source-placement and mesh-strain regressions when
clearance improves. These local corrections are not promoted solver defaults.

The [frozen walk-foot diagnosis](reviews/salvage-walk-feet-diagnosis.md) retains
almost identical floor errors when each boot is made rigid. Compare rigid limb
surface controls with the actual binding before attributing contact failure to
skinning. Separate ankle translation, foot orientation and local shape change;
a sole can penetrate even when bone lengths are exact. Static multipose binding
or memory examples do not establish stance timing or temporal support.

The [coupled walk-contact trial](reviews/salvage-walk-contact-fit.md) improves sole
support by fitting leg motion and reachable pelvis placement together. Check hip
height against limb reach before freezing the upper body's world position. A
shared upper-body translation can preserve pose while restoring support, but must
be reported. Compare observed-region fidelity, actual sole contact, inferred belt
residual and deformation separately; improved grounding can worsen far-view
alignment and crotch strain. Keep contact priors and camera uncertainty explicit.

The [far-foot and crotch follow-up](reviews/salvage-walk-far-foot-and-seam.md)
shows why saturated anatomical bounds should be audited against source rays and
reachable contacts. Fit motion first, then freeze it for skin repair. A local
weight smoother can improve the worst seam while worsening widespread distortion;
compare coupled posed-edge fitting, surface displacement, compression and excluded
poses. Preserve per-case regressions even when the current walk improves.

The [coupled walk-posture trial](reviews/salvage-walk-posture-fit.md) reduces
persistent waist lean while preserving the supported pelvis and both boot surfaces.
Regional repairs can carry forward a bad torso: explicitly recheck signed posture
bias and opposing spine bends before freezing upper-body motion. Reattach arms
when shoulders move and report their source/clearance regressions. A bounded
upright-walk prior is not recovered 3D truth or a prior for falls; better torso
strain does not waive a worsened shoulder pinch.

The [arm reattachment and shoulder tests](reviews/salvage-walk-arms-and-shoulders.md)
improve arm motion on the corrected torso using a posed 3D body envelope, but
reject three local shoulder-weight repairs. Refit arms after shoulder placement
changes and keep motion separate from skin tests. Dominant bone labels are not
semantic surface regions: a clavicle-dominant vertex may legitimately blend into
the neck/head. Inspect neighboring support transitions and excluded poses before
removing distant influences or imposing a fixed anatomical support set.

The [missed arm/body intersection](reviews/salvage-walk-arm-intersection.md)
invalidates clearance inferred from a bone-selected torso hull: thigh-weighted
overalls and proximal forearm vertices were missing from its coverage. Audit
actual skinned triangles against the full relevant body surface, at keys and
subframes; report upperarm folds separately from forearm/hand passage. Better
source pixels, hull clearance or skin-strain aggregates cannot override actual
crossings. Retain failed contact corrections when they sacrifice source fidelity;
do not keep increasing outward arm offsets until a proxy score passes.

The [visible-hand/contact test](reviews/salvage-walk-visible-contact.md) shows
that a full hand center can align while its visible surface disappears inside the
body. Measure rendered visibility and source error together, keep missing regions
as failures, and compare common visible observations when coverage changes.
Local surface penalties and extra arm freedom reduce crossings but still lose
source fidelity here. Validate a contact/visibility objective on a known rendered
trajectory before further tuning against uncertain AI-video depth.

The [known arm-motion control](reviews/salvage-arm-contact-control.md) exposes a
concrete failure even with exact rendered observations: the full objective moves
away from a correct clear pose and introduces arm/body crossings. Build contact
regions from complete triangles, including mixed upper-arm/forearm boundary
vertices; dominant-bone point sampling can omit the penetrating part of a face.
Keep actual-crossing checks at keys and subframes, and require preferred-pose
terms to preserve feasible motion in a correct-start control. Pixel-perfect hand
centers still do not determine 3D arm orientation or a completely hidden arm;
record absent observations as unavailable and test stronger calibrated evidence
separately. This local failure does not diagnose upstream GPU inference or qualify
new solver defaults.

The [actual-triangle repair control](reviews/salvage-arm-triangle-repair.md)
preserves a clear initialization exactly and rejects every failed recovery
checkpoint. Keep contact detection, correction and acceptance separate. A finite
triangle's extended plane is not a valid global nonpenetration constraint on a
curved body: the tested correction rejects known clear motion and worsens recovery.
Verify that corrective constraints admit a known feasible pose before fitting;
use local intersecting features and retire inactive contacts when testing a new
method. Retain the actual mesh-crossing gate and minimum-change control, but do
not promote a correction merely because its rejection gate works.

The [finite local-contact test](reviews/salvage-local-contact.md) removes all
sampled arm/body crossings on a known control while preserving its exact clear
start, but still rejects the saved walk because crossings and observation losses
remain. Validate the corrective geometry on both separated and intersecting
finite features, release inactive contacts, and retain the independent mesh gate.
A passing synthetic contact control is not exact 3D recovery or a passing saved
sequence. Report common-visible errors with missing coverage; apparent source
improvement can result from losing the difficult observations. Test feasible
initialization and clearance-preserving updates as a separate hypothesis before
escalating contact weights or promoting the local repair.

The [shared measurement gates](measurement-gates.md) now integrate those rejection
checks into export quality and saved-concept rechecks. Supply hash-bound triangle
regions and checked visible-surface observations; missing evidence cannot approve
an export. Compare fit/held-out coverage and common-visible errors, and inspect
actual exported subframes. The [fresh fall test](reviews/salvage-measured-fall.md)
confirms the gates run end to end while rejecting source mismatch, crossings and
an unsettled finish. This promotes measurement and rejection only; experimental
contact repairs and walk-specific priors remain outside the shared solver.

The [bounded root/contact recovery](contact-recovery.md) is now an optional
post-inference stage. Check whether a model predicts root-relative motion before
expecting ground travel or landing. Recover world placement and limb support
together while preserving a constrained pose prior; keep source fidelity and
unobserved depth visible. The [Salvage control and fall](reviews/salvage-contact-recovery.md)
retain improved landing/ending and reject looser-rotation and flatter-hand trials
that regress independent checks. Retry failed review rendering separately from a
completed numerical solve. Support shape matters: minimum height alone permits
fingertip contact, but a flatness prior can also worsen source alignment.

## Choose the motion path

Declare the path in the review record before producing motion. For standard
humanoid actions, develop **complete 3D action retargeting** on a reusable qualified
rig. For novel actions without a suitable source motion, use **video-driven
reconstruction** as an experimental path. See [workflow paths](workflow-paths.md)
for current implementation and limits; there is no automatic route selector yet.

Direct retargeting does not need video generation, CoTracker or R-DMesh. SkinTokens
is one possible upstream rigging method, separate from the motion source. The
latest direct-run experiment used explicitly placed joints and Blender binding,
so it does not validate SkinTokens or the remote GPU pipeline.

## Order of work

For the active nonhuman path, keep the **SkinTokens skeleton** and apply
[per-character rig calibration](skintokens-rig-calibration.md) after binding/
compression/transfer, before video motion fitting. Separate weight calibration
from joint/pivot changes and freeze the rig version before evaluating an action.
The [dog trial](reviews/dog-skintokens-calibration.md) improves independent skin
probes but rejects its hop refit: better binding cannot approve worse recovered
motion. This is an experimental calibration stage, not a new default processor.

The [known crouch control](reviews/dog-crouch-control.md) identifies a signed
front-elbow range error and shows that matching paws can leave knees/hocks wrong.
Require known-pose feasibility under the actual bounds and intermediate-joint
evidence before accepting a pose. Exact synthetic labels, including hidden joints,
are a diagnostic control, not demonstrated automatic observation recovery. Its
range-only AI-hop replay remains rejected; preserve that result separately.

**Intent, output representation and rig → source selection and evidence → motion
recovery/review → early target-rig pose trial → full transfer and skeleton/contact
review → deformation → loop or ending → export and engine review.**

For direct retargeting, the early trial uses the supplied action. For video
reconstruction, first establish a promising recovered motion, then test its
difficult poses on the target rig before extended surface polishing. This is
a feasibility check and does not replace full-clip motion/deformation review.

Declare playback intent at the beginning; finish its exact boundary after the
motion is convincing. Work may produce diagnostic artifacts at any stage. An
unreviewed export remains a candidate rather than a completed animation.

Optional semantic advice belongs alongside source review, before GPU recovery.
The [TypeSafe source-review pilot](reviews/typesafe-source-review.md) can suggest
an action/playback checklist and interpret a supplied written observation. It has
not qualified automatic routing or source approval: it falsely inferred a stable
hold from a successful return. Keep phase and visibility coverage explicit, leave
unreviewed requirements unknown, and preserve existing rejection/acceptance gates.
Intended bow/fall lean, jump flight and one-shot endings need their own requirements;
a generic upright, grounded, looping prior must not silently override the action.

The opt-in [source coverage helper](reviews/source-review-coverage.md) now checks
explicit source-frame, channel, scope and method coverage before retaining a positive
semantic suggestion. It withholds the saved bow's unsupported ending claim; a separate
25-frame review finds standing posture with tail motion. This is a deterministic
review-policy improvement, not improved model accuracy or automatic source approval.
Use the per-requirement fields in the review template on subsequent animations.

| Stage | Evidence to save | Decision before investing downstream |
| --- | --- | --- |
| Intent and rig | Character/action, style, in-place or root motion, loop or one-shot; source hashes; axes, scale, hierarchy, joint placement, limb proportions; independent articulation poses | Establish usable anatomy and basic binding. Identify asymmetry as intended or unresolved; a rigging provider's success is not qualification. |
| Source and visibility | Direct path: complete 3D action, source rig, timing, provenance and target correspondence. Video path: source clip and selected frames; camera assumptions; action/identity consistency; limb observation inventory, gaps and rejected tracks | Does the source actually contain the requested action? Is cadence repeatable for a loop, or is there a usable finish for a one-shot? Record missing/depth evidence and how it will be inferred. |
| Motion transfer/recovery | Declare direct retargeting or video reconstruction; pin source action/mapping for direct transfer, or camera/tracks for reconstruction. Frozen rig and baseline; selected action prior with provenance; fit/held-out region errors; cadence and phase confidence | Fit the action without a skin-strain objective that suppresses needed movement. If cadence or evidence is ambiguous, retain that uncertainty rather than inventing measured contacts. |
| Early skeletal transfer, for bone-driven delivery | Required versus actual representation; frozen motion/rig/weights; selected difficult poses with times and reasons; independent articulation probes and prior binding failures | Establish whether the actual target rig can reproduce the action before polishing the entire surface sequence. Separate joint-placement, binding and motion-fit problems. A successful rig file or promising morph preview cannot pass this stage. |
| Skeleton and contacts | Synchronized source overlay and an orthogonal view, normal and slow playback; support/swing/flight intervals; torso posture, limb coordination, joint bounds and temporal behavior | Review whether the entire body performs the intended action. Measure each foot's surface contact, clearance and rotation. Reject a shuffle that scores well as a run. |
| Deformation | Accepted motion hash; posed mesh from both sides; per-region strain, attachments, clothing gaps, penetration, material appearance; separate challenge poses | Freeze motion while testing skin/rig repairs. Preserve protected regions and surface correspondence. Evaluate local failures as well as aggregate improvements. |
| Loop or ending | Exact chosen interval and time origin; pose/velocity/contact continuity across repeated seams, or intended end behavior | A loop must replay smoothly; a one-shot must finish as specified. Recheck motion and deformation if timing or poses change. Do not force closure to conceal a bad source cycle. |
| Export and engine | Reimported files, roundtrip comparison, target-engine normal/slow playback and subframe sampling around impacts/seams | Approve only what was actually checked, on the exact delivered files and playback configuration. File creation or an interpolation flag is not playback evidence. |

Review within the task's existing authorization. These decisions call for
evidence and judgment, not repeated permission requests. Record who reviewed
what; an agent review must never be presented as user acceptance. Explicit user
rejection remains controlling for that candidate.

## Separate evidence from priors

For every consequential constraint, identify its origin:

- **Observed:** accepted point identities and frames, visibility coverage and
  camera evidence. A skin-weight region is an inferred region, not proof of a
  joint's orientation. Held-out points from the same video are not 3D truth.
- **Inferred:** gait phase, hidden limbs, floor, belt speed, anatomical axes and
  motion priors. Record assumptions, applicability, confidence and conflicts.
- **Unknown:** unobserved depth, unreliable regions and untested behaviors.
  Missing coverage must not become a zero-error result or a passing check.

Use action-specific profiles. The intended energetic biped run may require
alternating support and flight; a quadruped bound has different coordination,
an idle has different contact behavior, and a jump has takeoff/flight/landing
events. Salvage's 36% duty, 27.2-frame cadence and arm constraints are case
evidence, not values to reuse on every animation. Flight duration imposed by a
prior does not independently verify flight in the source.

Source plausibility is a separate requirement from action recognizability and a
clean ending. Before GPU recovery, inspect normal-speed weight shifts, momentum,
support transitions and settling. A mechanically odd fall does not become a good
reference merely because it contains an inversion and a get-up. Preserve rejected
sources as negative evidence; do not tune reconstruction to imitate them. This
review is performed within existing authorization and does not require a new
user approval step.

Multiple views add evidence only when their timing, identity and cameras are
consistent. Independently generated views are not automatically synchronized
observations of the same motion.

For image-conditioned camera orbits, test a frozen asymmetric pose with exact
rendered truth before treating the generated angles as new observations. Check
camera compliance separately from geometry, and inspect prompt expansion for
invented anatomy or reversed side labels. The
[H3 camera-control test](reviews/salvage-h3-camera-control.md) preserves recognizable
identity but fails camera/scene consistency; its hidden limbs remain unverified.
A close return to the input view does not validate the intermediate views. The
[simpler-arc follow-up](reviews/salvage-h3-camera-exploration.md) substantially
improves view agreement with a level source camera, while retaining hold drift
and geometry differences. Treat this as source-preparation evidence from one
known pose, not calibrated hidden-limb observations or a general default.
The [actual-fall keyframe trial](reviews/salvage-h3-fall-keyframes.md) reveals
useful arm views but clips the landing hand. Check full-frame coverage separately
from final-hold stability, preserve the original camera/texture conditions, and
keep generated markings and static pose orbits separate from verified surface
correspondence and synchronized motion observations.
The [landing-margin trial](reviews/salvage-h3-landing-margin.md) removes clipping
with recorded canvas padding and preserves separate hand regions, but flow
tracks disagree with coarse anatomical centers. Keep framing, regional identity,
surface-point tracking and joint localization as separate checks; a stable point
on a hand is not automatically a measured wrist joint. Retain the worse final
hold when reviewing the padding benefit.
The [neck-placement trial](reviews/salvage-neck-placement.md) preserves facing,
bone lengths and the body/hand mesh, but yields only a small source-error
improvement and remains worse than the original baseline. Repeated local
repairs are a signal to revisit the whole-body hypothesis and available motion
degrees of freedom; do not keep adding regional losses to an unsuitable pose.
The [neck-placement test](reviews/salvage-neck-placement.md) improves head-center
alignment modestly while preserving facing, but exposes incompatible placement
under the frozen torso/neck-base assumptions. Check kinematic reachability before
locking a normalized-image orientation into a later fit. Treat facing estimates
as uncertain constraints in a coupled upper-body solve when necessary. A fixed
rest-pose crown point is also not always the visible top of a rotating cap;
keep material correspondences and image extrema separate.
The [coupled upper-body test](reviews/salvage-upper-body-fit.md) resolves much of
that head-placement conflict but trades away facing and preserves an incorrect
support pose. Baseline hand anchors are preservation priors, not measured contact
truth. Evaluate observed hand placement and whole-body support before freezing
them. Report each hand's penetration and drift: an improved aggregate maximum
can conceal a worse hand. Retain placement, facing and deformation regressions
separately rather than accepting the fitted head center alone.
The [head-structure test](reviews/salvage-head-structure.md) uses rendered regions
and temporal global orientation selection to produce a more plausible bowed
head in sampled landing views. Normalized shape improves while original-image
placement worsens. Score facing and raw placement separately and require both;
normalization must not hide a misplaced head. Preserve semantic uncertainty,
known-control outliers and fixed-body regressions before promoting this local
experiment to an upstream estimator.
The [head-feature test](reviews/salvage-facing-features.md) reduces identified
nose/cap image error while leaving facing wrong and worsening held-out head
alignment. Verify feature identity on the textured mesh, use actual surface
points with visibility checks, and test recovery from wrong initial poses.
Two well-matched image points and a passing known-pose control do not establish
correct whole-head orientation on generated video. This remains a manual
evidence experiment, not an automatic detector or promoted solver default.
The [body/camera follow-up](reviews/salvage-h3-body-camera-fit.md) shows that freeing
body orientation improves source-only alignment, but adding an adjustable H3
camera still worsens the matched source checks. Both candidates retain incorrect
head facing and increase hand penetration. Require orientation-sensitive,
visibility-checked evidence and per-contact full-mesh validation; matching head
or hand outlines alone does not establish facing or floor contact.
The [H3 hand-region fitting trial](reviews/salvage-h3-region-fit.md) compares a
source-only correction with an added-view correction on the actual mesh.
Calibrated synthetic views help, but the real inferred view worsens source
agreement despite reducing hand penetration. Preserve this ablation, and test
camera/body alignment before interpreting a better novel-view objective as
better 3D motion.

## Contact and quality measurements

Measure the moving **material point on the boot/paw surface**, including rotation,
when testing contact speed. Ankle or foot-centroid speed alone can hide slipping.
Declare floor, units and actor velocity: an in-place animation may have backward
support motion under an explicit belt model, whereas world contact includes
actor motion. Record intervals and coverage so excluding contacts cannot improve
the score artificially. Check clearance, penetration and orientation together.

Measure lateral posture in a declared common body-heading frame across the
pelvis, spine and head, and check fixed skinned torso/head centerlines. Report
forward pitch separately. An upright chest can hide a leaning lower body or
compensating twist; a single bone must not approve whole-body posture. Record
both persistent signed bias and peak sway. Select posture limits for the action;
the [Salvage repair](salvage-whole-body-posture.md) is one experimental profile.

Report source error per visible region, action timing, posture, coordination,
joint acceleration/jerk, actual contact behavior and deformation separately.
Freeze comparison regions, normalizations, thresholds and sampled intervals
before a trial. Include worst frames and held-out configurations; global
averages cannot excuse a damaged far paw. Frame-rate checks are relevant around
contacts and seams because good sampled keys can still interpolate badly.

Treat influence compression as its own lossy stage. Keep the normalized dense
binding and evaluate dense versus compressed weights on the same skeleton,
source action and independent poses before export. Include local edge strain
and regional regressions alongside vertex displacement: fitting each vertex's
average motion can still damage short edges between neighboring supports.
The [conditioned compression trial](salvage-conditioned-compression.md) improves
global maxima but remains rejected; neither truncation nor the fitted codec is
a qualified default for this character.

Measure GPU startup separately from inference. Record pod/agent readiness,
Blender-service readiness, model import/load, prediction, transfer and download
as separate phases. Reuse an already-running service within a job batch and save
completed prediction artifacts before export, so export failures do not require
another prediction. The [guarded lazy Blender startup](skintokens-startup.md)
has live service and saved-character export/reload checks. Its
[exporter repair](skintokens-export-repair.md) retains actual armature object
references and clears weights over the complete vertex range. It is enabled
locally and remains opt-in for other pinned deployments. Do not report
service-only timing as end-to-end GPU speed, or keep a paid
pod running after the authorized work just to improve warm-start numbers.

If source fidelity and plausibility conflict, localize the disagreement. Possible
causes include the video, camera, tracks, rig proportions and chosen prior.
Preserve both measurements; do not call the disagreement resolved by lowering
one loss or distorting the rig to accommodate another layer.

## Bounded iteration and promotion

Candidate selection must retain separate motion and deformation decisions. The
[dog hurdle skeletal conversion](reviews/dog-actionmesh-hurdle-skeleton.md) reduced
surface error with a longer solve while roughly doubling front-paw/wrist strain.
Reject such a change as a repair when it violates the frozen regional criteria;
do not compensate through an aggregate score. If every candidate fails a required
check, retain a clearly labeled diagnostic and identify the next failing layer.
Do not rerun unchanged GPU recovery to address a local transfer or export defect.

1. Save the baseline, hashes, failure views and one testable hypothesis. Choose
   the failing layer and a bounded run/step budget before executing.
2. Make the controlled change on the existing target. Keep unchanged inputs
   fixed; if several constraints form one hypothesis, describe that bundle and
   avoid claiming which individual constraint caused the improvement.
3. Reload the outputs and compare both benefits and regressions. Review normal
   playback, both sides, impacts and seams. Retain failed trials with reasons.
4. Stop to diagnose when the hypothesis fails, constraints conflict or the same
   visual failure persists. A further run needs a stated evidence-based change.
   Do not jump to another asset or keep tuning thresholds until a gate passes.
5. Treat a single-character success as a candidate. Promote shared defaults only
   after known-motion recovery and independent saved cases support the change.

For generalization, first use trusted motion on the active character when
available. Verify that it is a valid reference; retargeting or native-looking
motion is not automatically ground truth. Render it with saved cameras, hide
one limb's observations in a copied cache, and compare reconstructed joints and
vertices against the retained truth. Include visible-region regressions,
contact and deformation checks. Keep tuning cases separate from evaluation
cases, retain exact-track controls and the saved fox/biped/raccoon/goat evidence.
If trusted target motion is unavailable, record that gap; use existing reference
benchmarks as supporting tests without claiming target-specific validation.

The [paired source-camera trial](reviews/dog-camera-angle.md) keeps identical
known turning-jump motion and changes only the bundled source azimuth/elevation.
The quarter view exposes one front paw better but increases recovered edge strain;
neither run recovers the action adequately. Keep visibility, body motion and
mesh deformation as separate checks. Validate generated opening orientation
independently from source-camera orientation: the first quarter alignment failed,
and a documented opening-only correction fixed that preview artifact without
fixing the motion. Preserve that failure and label posthoc pose scores exploratory.
This diagnostic does not promote a camera default or replace the SkinTokens rig.

## Review record and invalidation

Keep technical results, visual/action decisions and delivery decisions separate.
Use `not_checked`, `needs_review`, `accepted` or `rejected` for each review stage,
with evidence, reviewer, reason and the exact artifact hashes. These are review
stage terms. Final summary status uses `passed`, `needs_review` or `rejected`;
individual stages can additionally remain `not_checked`. A technical pass never fills in an
unperformed visual review. An unchanged rejected asset stays rejected after a
recheck. A revised asset needs fresh evidence, not inherited acceptance.

Changing a source clip, camera, observation mask or anatomical rig invalidates
dependent motion and delivery evidence. Changing skin invalidates deformation
and export evidence; a motion result can be reused only if its rig/transforms
are identical. Changing timing or loop boundaries invalidates contact, temporal,
deformation and playback evidence. Changing the exported bytes or engine player
requires delivery revalidation. Preserve earlier decisions as history.

## What is implemented today

| Capability | Current implementation and limit |
| --- | --- |
| Rig preflight | Shared qualification plus explicit anatomical pose profiles; diagnostic overrides do not establish a usable rig. |
| Observation inventory | Shared inventory and unresolved-evidence items; opt-in `complete-cyclic` fills periodic gaps with explicit assumptions and observed-boundary anchoring. No default promotion. |
| Source/action and skeleton review | Working process plus review artifacts; not a general automatic semantic gate in `run_concept`. |
| Running/contact prior | Salvage experiment only; see [results](salvage-running-prior.md). No shared solver-default promotion. |
| Mesh/export/playback checks | Shared `check-motion` and post-export quality; see [technical contract](motion-quality-workflow.md). |
| Visual rejection preservation | Shared hash-bound review records preserve rejection of unchanged output bytes across rechecks. Legacy experiment rejections remain in their own records. |
| Whole-workflow acceptance | Shared `summary.status` and `export` require rig/technical eligibility and current review evidence. Numeric results remain in `technical_status`/`technical_export`, with artifacts in `candidate_export`. |
| MoCapAnything reconstruction | Explicit `--motion mocapanything` route with paired reference/camera inputs, float32 inference, saved intermediate arrays, selectable decoding and shared reviews. Local MPS integration is exercised; no automatic RunPod motion deployment or animation-quality promotion. |

The [shared implementation and Salvage restart](pipeline-restart.md) add local
replay and known-motion controls. Missing reviews do not prevent diagnostic export,
but they do prevent a final acceptance status. Review records do not automatically
judge animation quality or confer user acceptance. The exact-projection benchmark
isolates recovery; rendered-video/tracking generalization remains separate.

The [cyclic-completion trial](salvage-cyclic-completion.md) adds a saved-motion
completion command. It improves numerical occlusion controls, but the source
candidate remains rejected: completion also propagates an incorrect donor pose.
Check donor motion, gap transitions and deformation independently before reuse.

The [direct-run trial](salvage-direct-run.md) adds explicit saved-3D-action
retargeting (`retarget-run`). It improves the deckhand's action read while exposing
an unqualified fresh bind. Standard action transfer and character qualification
remain separate stages; an attractive retarget cannot approve skin deformation.

The [controlled SkinTokens deckhand test](salvage-skintokens-test.md) separates
normalized dense binding, influence compression, voxel processing and transfer.
Use triangle/corner identity when seam copies have different weights; nearest
position can silently select the wrong copy. Check local deformation alongside
seam continuity: transfer can close seams while worsening internal stretching.
Keep raw decoder output and normalization metadata; export influence count is
separate from the learned token budget. These are diagnostic requirements; the
new trial does not promote a skinning or postprocessing default.

The [deckhand seam/compression follow-up](salvage-seam-compression.md) closes tested
seams and improves fidelity to dense weights using independent compression
calibration. It also preserves a knee-bend regression and unresolved dense-binding
defects. Compression fidelity, seam continuity and local deformation are separate
requirements; improvements to the first two do not approve the third.

The [SkinTokens rig-stage plan and anchored-bind trial](skintokens-rig-stage.md)
distinguish input preparation, neural prediction, dense binding, compression,
transfer and motion checks. The action-independent anchored solve improves several
dense regions but regresses arms, especially after compression; it remains an
experiment. Dense articulation should be inspected before exporting/animating,
while the shared actual-GLB qualification remains in place. Improving inference
itself requires a separately tested input or conditioning change; moving a repair
onto the GPU pod does not establish that improvement.

The [supplied-skeleton SkinTokens test](salvage-skintokens-conditioned.md) executes
conditioning on the deckhand. The model preserves the decoded skeleton prefix,
but tokenization changes exact rest positions and an unused control root is trimmed.
Dense peak strain improves while regional regressions remain; ordinary four-weight
compression introduces major crotch damage. Retain dense and compressed reports
separately. Save prediction evidence before transfer and retrieve it on failure:
an upstream armature-name lookup failed after successful inference, and local
identity-based transfer recovered the same prediction without resampling.

The [held-out deckhand tumble trial](reviews/salvage-conditioned-tumble.md) reuses
the saved conditioned SkinTokens binding for a new nonperiodic video action.
It separates rig reuse, source generation, GPU tracking, skeletal recovery, and
deformation review; no running prior or stationary-foot cleanup is assumed for
hand/back support. See the trial record for its current result and limitations.

The [natural fall R-DMesh comparison](reviews/salvage-goofy-fall-rdmesh.md) reuses
the revised source and saved SkinTokens rig for one GPU surface reconstruction.
Raw motion already misses the fall; rest anchoring changes it negligibly and
skeletal fitting adds distortion. Preserve raw reconstruction and inspect it
before blaming binding or export. Vertex-cache routing cannot establish action
fidelity or qualify a reusable skeleton animation.

For a failed video-conditioned GPU run, inspect the **exact model input**, including
remote matting, internal cropping/resizing, frame selection and first-frame handling.
Save those artifacts before cleaning up remote intermediates. The
[deckhand conditioning audit](reviews/salvage-rdmesh-conditioning-audit.md) finds
hand clipping and a case-derived rectification override while ruling out an obvious
asset/axis mismatch. Keep camera assumptions, video appearance and disabled model
features explicit; test them separately before changing skinning or solver defaults.

The [deckhand additional-view trial](reviews/salvage-fall-multiview.md) produces
coherent broad fall phases from four inferred angles but no accepted hidden-arm
surface matches. Separate generated motion consistency from correspondence: a
model may invent unseen tracking colors while preserving a plausible action.
Compare actual-rig turnarounds before interpreting foreshortening as a pose error,
and retain regional zero-coverage results before investing in a multiview solve.

For generated additional views, run anatomical correspondence preflight **after
view generation and before temporal tracking/fusion or another motion-recovery
run**. Test known rendered identity and appearance-change controls, preserve
left/right uncertainty, and measure complete limb coverage rather than total
point count. Then validate temporal tracks and camera consistency. Keep surface
vertices, coarse region seeds and internal joint centers as distinct observation
types; one cannot silently replace another in the solver.

The [deckhand anatomical preflight](reviews/salvage-fall-anatomical-preflight.md)
finds plausible far-hand seeds in all four generated angles using homologous
reference features, but no complete far-arm chain. It remains rejected for solver
constraints and regresses other-region coverage. This is an opt-in local
experiment and a workflow check, not a new automatic stage in `run_concept` or
a multiview input supported by the current R-DMesh adapter.

The [local far-arm tracking test](reviews/salvage-fall-arm-chain.md) follows those
hand proposals through the fall. Tracks lose identity after the initial poses,
and fixed-camera agreement remains poor; there is no usable landing estimate.
Retain visibility failures even when a drifting point stays on the foreground.
For articulated motion with occlusions, test anatomical reacquisition at later
phases and short track intervals. Fixed limb lengths can constrain an arm but
cannot independently determine the elbow or turn a coarse region into a joint.

The [phase re-detection test](reviews/salvage-fall-reacquisition.md) recovers later
hand candidates but confuses boots with hands and fails to reconnect their side
identity. Keep candidate coverage separate from verified anatomical coverage.
Require articulated detector controls, hand/foot negatives, joint connectivity
and side/occlusion checks before promoting re-detections to motion constraints.

The [MoCapAnything V2 deckhand trial](reviews/salvage-fall-mocapanything.md) tests
learned video-to-position-to-rotation recovery on the same fall. It executes
quickly but fails both the action and a known-neutral reference control. For a
new recovery backend, validate a released example and known reference poses
before interpreting custom-character failure as an action or skinning problem.
Review predicted positions separately from rotation FK: valid rotations and
fixed bone lengths can still encode incorrect motion. Preserve source timing,
declare missing root travel, and stop before skinning a rejected skeleton.

The [official-example and deckhand input audit](reviews/salvage-mocapanything-preflight.md)
finds a broken MPS half-precision image-feature path and a local/global offset
mix-up in that experimental adapter. Full-precision features and correct offsets
recover the broad fall, while limb rotations still fail. Validate the image
encoder separately from the motion network when changing precision or devices;
finite tensors and network-only CPU/GPU parity are insufficient. Compare custom
input fields against the backend's own loader, including units and padding,
instead of relying on names such as `rest_pose`. These fixes remain scoped to
the MoCapAnything experiment; they do not qualify a delivered animation or
diagnose older backend runs.

The [fixed-length kinematic trial](reviews/salvage-mocapanything-kinematic.md)
reduces agreement error to recovered joints by 69% yet folds limbs unnaturally.
Audit inferred segment lengths before fitting endpoints: an anatomically valid
rig cannot exactly reach an inconsistent skeleton. Preserve the initializer as
a comparison; its direction-based motion can look better despite higher endpoint
error. Distinguish measured joint locations from inferred depth, and validate
hinge axes, twist assumptions and contacts before accepting a kinematic cleanup.

The [anatomical hinge and depth trial](reviews/salvage-mocapanything-hinges.md)
passes local bend constraints but barely changes the failed pose: unrestricted
shoulder/hip rotations can accommodate the same incorrect limb directions.
Validate body-relative bend planes and parent orientation as well as local hinge
angles. Reduced depth weighting does not turn model-predicted camera-plane joints
into measured video evidence. Preserve regional and temporal regressions even
when every anatomical constraint and export check passes.

The [upstream articulated-control trial](reviews/salvage-mocapanything-upstream-controls.md)
uses actual-character renders with exact joint targets to assess raw learned
stages before cleanup. Test image-to-joint inference separately from exact-joint
input to the rotation stage; the latter exposes rotation failures that better
video alone cannot be assumed to fix. Keep reference images and their matching
3D poses/camera orientations together. A three-quarter reference reduces control
error on the deckhand, but the raw fall still fails. If testing a character pose
memory bank, exclude held-out articulation and orientation controls from that bank;
reference identity checks and calibration examples are not generalization evidence.

The [inference-time memory trial](reviews/salvage-mocapanything-memory.md) supplies
17 exact pose/rotation examples but does not improve the video-driven result.
Verify how many examples the model actually consumes and compare exact-joint
versus frozen inferred-joint inputs. A small exact-input benefit can reverse on
unseen orientations with noisy inferred joints. Preserve pose and orientation
exclusions, regional regressions and source-view failures before expanding a
calibration bank or promoting it into the workflow.

The [geometric rotation-decoder trial](reviews/salvage-geometric-decoder.md)
recovers exact eligible poses and actual mesh surfaces, but anatomical roll
regresses surface error with video-inferred joints versus the simpler prototype.
Evaluate rotation changes on both exact and frozen inferred inputs, measuring
corresponding mesh vertices as well as joint positions. Include an unobservable
leaf-twist negative control, flag weak bend planes, and preserve the simpler
baseline. Correct joint heads do not determine hand/head orientation or qualify
deformation, contacts or a finished animation. Keep this decoder opt-in until
noisy-input surface regressions and held-out motion evidence justify promotion.

The [integrated MoCapAnything route](mocapanything-pipeline.md) now connects the
corrected input adapter, learned inference and geometric decoding to `concept`.
Keep rigging separate: SkinTokens can prepare the upstream rig, but a concept run
does not regenerate it. Hash-verified stages retain exact masks/crops/features and
raw predictions so decoder/export retries do not repeat inference. Preserve
fractional source timing through Blender and reimport, and distinguish surface
roundtrip after seam splitting from verified rig/weight correspondence. The
[integration parity test](reviews/salvage-mocapanything-integration.md) reproduces
the saved fall's predictions without changing its rejected motion-quality status.

The [checked-landmark sequence trial](reviews/salvage-landmark-fall.md) improves
contact height and median held-out pixel error while worsening an impact frame,
maximum error and final settling. Keep checked anatomical observations in native
image coordinates with the matching camera, and distinguish approximate surface
correspondences from hidden bone centers. Reserve observation times from the fit
and report worst-frame/region errors alongside medians. Sparse pose matches plus
soft temporal penalties do not establish a coherent trajectory; review the motion
between them and the exact ending before accepting or automating the solver.

The [continuous-curve/body-support trial](reviews/salvage-curve-fall.md) improves
temporal consistency and the imposed ending, but retains a pre-impact pose
regression, worse floor penetration and hidden-depth error. Distinguish fitted
continuous motion from sampled-export interpolation: check both at subframes.
Label source-derived terminal holds and support normals as assumptions, preserve
all limb-contact checks when adding torso support, and treat repeatedly reviewed
holdout frames as development regressions rather than fresh validation.

The [whole-action procedural fall trial](reviews/salvage-procedural-fall.md) makes
candidate search and native Blender baking concrete, but its selected template
loses source fidelity and worsens arm deformation. Qualify the motion family
before expanding a search: many variants cannot supply a missing reach, impact or
collapse phase. Report fidelity and plausibility separately, and do not let a
combined score hide either regression. Static IK targets reduce sliding without
proving anatomical palm orientation or believable support. Check the reloaded
bake between frames and retain failed candidates without promoting solver defaults.

The [authored reach/catch/collapse trial](reviews/salvage-collapse-fall.md) improves
the action seed but loses torso contact during video fitting. Preserve reviewed
support events explicitly: a penetration-only penalty allows a body to float.
Audit contact height and orientation before and after fitting, and retain the
authored seed when optimization erases its action. A native bake and improved
landmark score do not establish a better fall.

The [hand follow-through trial](reviews/salvage-hand-followthrough.md) preserves
support while changing wrist timing, but leaves the fixed finger silhouette and
increases catch-up acceleration. Inspect rig articulation before prescribing more
timing variation: a single rigid hand bone cannot supply finger curl or thumb
motion. Preserve contact surfaces and measure temporal regressions when adding
asymmetry; different timing is not automatically smoother or more natural.

The [wrist-alignment repair](reviews/salvage-wrist-alignment.md) identifies a
separate failure: independently flattening palms while forearms remain angled
creates a wrist kink. Check relative hand/forearm orientation before blaming
missing fingers. A wrist limit can reduce the kink while accelerating the palm
turn, so review both articulation and contact timing. Preserving joint positions
does not preserve skinned contact surfaces when forearm/hand rotations change.

The [new jump trial](reviews/salvage-jump.md) improves source agreement while
retaining flight and stance ankle targets through a bounded fit. Encode reviewed
support phases in the motion generator when appropriate, then audit actual boot
surfaces: fixed ankles still permit skin-induced sliding and penetration. Report
worst-case deformation regressions and subframe floor errors separately. Disclose
source deviations such as an unrequested turn and distinguish manual phase/point
annotation from an automated observation stage.

The [jump shirt/heading correction](reviews/salvage-jump-heading-fix.md) catches
a rotation error that joint-position checks missed: leg direction alignment lost
the actor's heading around the limb axes, twisting blended clothing. Preserve
heading when constructing segment rotations, and check known rigid-heading
changes on both joints and skinned vertices. A correct centerline does not prove
correct limb twist or clothing deformation.


The [reusable authored-motion path](authored-motion.md) now separates continuous
action recipes from experiment scripts. Pin the rig, camera and source evidence;
keep anatomy, phase timing and hidden-side priors explicit. Compile and test full
skinned heading before bounded fitting, reserve observation frames, and report
source improvement separately from surface regressions. The [jump integration](reviews/salvage-authored-workflow.md)
establishes parity and BVH serialization only. Continuous recipe subframes are not
the native Blender bake; existing contact, deformation, visual and engine review
requirements still apply. A reusable interpreter does not automate recipe creation
or make its character-specific priors universal.


The [observation-preparation stage](video-observation-preparation.md) adds sparse-seed
point propagation ahead of fitting. Keep semantic seed identity explicit; stop
tracks on loss and retain gaps instead of interpolating through occlusion. Evaluate
available-point error alongside missing coverage and independent-seed disagreement.
Admit only inspected points with source/report hashes, preserving reserved frames.
The [jump trial](reviews/salvage-observation-preparation.md) replaces some manual
placements but rejects silhouette-derived phase timing. Projected foot height is
not ground contact; do not update an action's support phases from an unqualified
image-space heuristic. Review points and phase proposals separately.

The [hand feature-group trial](reviews/salvage-hand-reacquisition.md) extends a later
seed through a visible recovery span but leaves the hard takeoff/airborne gaps.
Distinguish seed-assisted backward extension from independent re-identification
of a lost hand. Keep correct baseline observations, reject competing paths and
shared-identity candidates, and test actual occlusion separately from appearance
change. Extra frame coverage does not establish anatomical identity, reduce the
current fit's manual inputs, or justify a new motion fit by itself.

The [dog SkinTokens paw-binding test](reviews/dog-skintokens-paw-binding.md)
adds a binding diagnostic: with reviewed limb identity, rotate a distal limb
independently and check whether unrelated paws move. Run this after skin
prediction/transfer and before motion fitting. A fitter may compensate for bad
weights; freeze motion to test a skin correction, preserve any trajectory
regression, then evaluate a separately recorded refit. The dog's anatomical
branch filter is an experimental policy, not a universal skeleton convention.

The [hard beagle hurdle test](reviews/dog-actionmesh-hurdle.md) exercises the explicit
source-coverage records on a new action. It rejects a failed crossing, records late
settling separately in the revised source, and stops before transfer when raw
recovery stretches the body. A mesh center that moves with the source is insufficient:
measure body-shape consistency alongside global travel before fitting a rig.

The [same-source centering repair](reviews/dog-actionmesh-hurdle-centering.md)
removes that catastrophic elongation while retaining recognizable jump poses.
For a traveling subject, test translation-only conditioning with exact pixel,
timing and inverse-offset preservation before changing the rig. Review the raw
surface across temporal-window boundaries. Shared cropping can change effective
image scale and the anchor mesh, so report this as a conditioning bundle; do not
claim a universal default or unique causal explanation from one case. Saved 2D
silhouette offsets are not calibrated 3D root motion. Paw shape and world contacts
remain separate unfinished checks in this trial.

The [pre-jump pose follow-up](reviews/dog-actionmesh-hurdle-prejump.md) catches an
additional failure: reduced torso strain hid the wrong relationship between the
front legs during preparation. Review action phases explicitly, including the
crouch, from side and three-quarter views. Inspect the model's effective crop:
near-transparent exterior pixels can consume most of its image area. A shared
foreground crop improved front-leg pairing on this case, but incomplete folding
and later foot/tail artifacts still reject the animation. Preserve those findings
separately; aggregate strain cannot qualify a pose or local deformation.

The [tail/hind-leg regression audit](reviews/dog-actionmesh-hurdle-rear.md) measures
those parts separately and finds that tail damage precedes the next window's new
frames. Inspect the anchor itself before blaming a handoff. Save intermediate
motion latents for a controlled decoder comparison; final mesh arrays alone cannot
separate motion-prediction error from displacement-decoding error.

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

The [turning-hop shape repair](reviews/dog-turn-hop-shape.md) lowers strain but
leaves the body twisted. Reject it before transfer; preserve source-pose fidelity
as an independent requirement. Decoder-time shape constraints remain a proposal.

The [decoder-boundary shape trial](reviews/dog-turn-hop-constrained.md) verifies
corrected anchor feedback but does not improve the rejected hop. Gate passing
and lower strain cannot qualify the pose. Preserve the negative result; this soft
projection is not a promoted prevention method. Use compact remote status queries
and download full records; the job exec API truncates output.

The [independent latent-shape diagnosis](reviews/dog-turn-hop-latent-shapes.md)
separates two failures: spatial decoding avoids the severe late ribbons but
already loses limb geometry at the jump. Inspect per-frame shape evidence before
trusting temporal correspondence. Changing-topology shapes are diagnostic pose
evidence, not a rigged animation; do not use shared-vertex strain on them. An exact
opening decode validates that control, not every subsequent pose. A direct clean-rig
fit to a few reviewed challenge poses is the proposed next trial, not a default.

The user instead selected the [surface-guided tracking correction](reviews/dog-turn-hop-surface-guided.md).
It removes much of the stretching but preserves wrong limb arrangements and
worsens target coverage. Measure surface distance in both directions and match
coverage by fixed region; proximity to some target surface cannot prove correct
correspondence. Missing matches remain unknown. The next tracking proposal should
test the first failed transition from a verified intact pose, not treat an
already-torn mesh as reliable point identity. This trial is not promoted.

The [sequential surface tracker](reviews/dog-turn-hop-sequential.md) starts from
an intact pose and substantially improves the late body shape, but misses the
fast leg poses and landing crouch. Keep it as a diagnostic, not qualified motion.
Audit actual previous-frame handoff and surface coverage per limb: inferred
continuity can prevent tearing while holding a missing limb in the wrong pose.
Report fast-phase regressions alongside ending improvements; numeric shape flags
cannot approve action fidelity or local anatomy.

The [motion-seeded follow-up](reviews/dog-turn-hop-motion-seed.md) improves the
first paw lift but fails the fast turn and landing. Review the neural prediction
before and after refinement: low strain after repair can hide a wrong pose that
began in the decoder. An exact first-step replay and verified corrected-frame
feedback do not validate later correspondence. Keep this four-step diagnostic
rejected; require explicit limb identity/structure before extending it.

The [five-pose skeletal recovery trial](reviews/dog-turn-hop-structure.md) puts
the existing skeleton inside recovery, using source landmarks and body-relative
independent-shape evidence. It preserves a coherent dog and improves the broad
action, but landing pose and skin deformation still fail. Track paw orientation
and head facing as well as centers; report missing observations and any tradeoff
in positional fit or local strain. Agent-applied landmarks are not validation
of automatic detection. Fixed bone lengths do not waive binding/contact gates.

The [fresh eight-legged spider test](reviews/spider-walk.md) delivers a verified
SkinTokens skeletal prototype, while leaving foot depth, planting and loop quality
unqualified. For many-limbed rigs, test each limb independently for contralimb
weight leakage before motion fitting, then challenge any weight repair on a
different rotation axis. Preserve raw reconstruction failures: an intact original
mesh and a passing skeletal fit do not establish a correct gait. Its geometric
leg partition and distal-core calibration are case-specific experiments.

The [spider video-guided trial](reviews/spider-video-guided.md) demonstrates a
case-specific alternative motion solve on the same SkinTokens rig. Missing foot
observations can produce incorrect distal poses despite excellent fitting scores.
Report landmark coverage and audit non-anchor feet separately. Label interpolated
anchor poses as priors, and assisted annotations as assisted; temporal smoothing
cannot establish hidden motion, planted contacts, or automatic generalization.

The [cropped spider CoTracker trial](reviews/spider-cotracker.md) fails the
predeclared coverage improvement gate despite accurate accepted tracks. Compare
coverage and common-point errors together; do not refit solely because the new
tracker's accepted-point error is low. Verify whether a wrapper returns raw
probabilities or already-thresholded visibility. A visible anatomical endpoint
need not be the same visible surface point through time; reacquisition requires
new image evidence, not merely ignoring visibility flags.

The [spider game-walk finishing trial](reviews/spider-game-walk.md) adds a planted
skeletal loop without another recovery job. For game cycles, measure actual sole
motion after matched world translation; an in-place foot is supposed to move
relative to the root during stance. Check velocity as well as pose at the seam,
including actual engine interpolation. Label authored stance timing, stride and
ground targets separately from video observations. Preserve the failed linear
export and the source-motion baseline; a scoped single-case pass does not promote
these contact parameters to shared defaults.

The [spider overlap/body review](reviews/spider-walk-clearance-body.md) records a
gap in that first loop check: planted soles and a closed seam still allowed two
neighboring legs to intersect, and averaging body motion made the result rigid.
For a many-legged walk, inspect every leg pair and retain purposeful torso rhythm.
Use sampled triangle checks on the actual export alongside contact and deformation
checks. If clearance requires a visibly poor pose, revisit authored foot paths and
stride length; do not use a low toe error to justify a distorted limb.

The [spider front-bend follow-up](reviews/spider-front-bends.md) adds a separate
articulation check: underconstrained knees can swivel around a planted toe even
when clearance and deformation pass. For assisted fitting, use stable body-local
bend directions where appropriate, measure knee swivel across the full cycle,
and keep accepted torso/rear-limb motion frozen while repairing the front legs.
