# Animation review: <character / action / candidate>

Copy beside the candidate as `workflow-review.md`, or update an existing record.
Do not overwrite experiment history. See [the workflow](../animation-workflow.md).
Empty evidence remains unknown; checkboxes and automated scores are not approval.

## Intent and provenance

- Workflow path: direct 3D action retargeting or video-driven reconstruction:
- Actual rigging method, motion source, and local/remote services used:
- Character-specific/manual setup versus automated steps:
- Character / action / style:
- In-place or root motion; actor speed/coordinate assumptions:
- For a video-driven gait: model-floor convention; source-floor status
  (calibrated/inferred/unknown) and evidence; any independently measured
  treadmill or root speed:
- Playback: loop or one-shot; expected finish:
- Required delivery representation; actual representation of each candidate:
- Bone-only contract, if applicable: driving skin/joints/tracks; morph count:
- Candidate path and hashes:
- Baseline path and hashes:
- Rig and source hashes: source action/mapping for direct transfer; video/camera/tracks/rejection mask for reconstruction:
- Source interval / FPS / units:
- Solver revision or script hashes, configuration and reproduction command:
- Active failure and its frame/view evidence:

## Evidence and assumptions

| Region or behavior | Observed evidence and coverage | Inferred prior and applicability | Unknowns or conflicting evidence |
| --- | --- | --- | --- |
| Near limbs | | | |
| Far limbs | | | |
| Torso / head | | | |
| Floor / contacts / cadence | | | |
| Camera / depth / view synchronization | | | |

For each foot, identify reviewed support frames, source visibility and
occlusion/confidence. Record minimum sole height against the declared model
floor after raw recovery, original-mesh transfer and skeletal fit. These are
stagewise diagnostics, not proof of physical penetration when the video floor
is uncalibrated. Do not turn a fit-derived belt speed into independent source
evidence. See the [boar floor audit](../reviews/boar-source-floor-and-belt.md).

## Coverage for each source requirement

Before interpreting a positive source-review suggestion, record the specific
requirement and its coverage. Use separate rows for standing pose and temporal
stillness, and for near/far contacts. A visible region is not automatically a
reviewed behavior. Missing evidence stays unknown; a fully reviewed check may fail.
See [the coverage helper and example](../reviews/source-review-coverage.md).

| Requirement / observable channel | Required phase and source frame indices / FPS | Actually reviewed frames and visibility gaps | Scope and method | Source/evidence hashes; reviewer; observation |
| --- | --- | --- | --- | --- |
| | | | | |

Declare whether coverage means every frame in an interval or only listed samples.
Keep visible 2D evidence separate from calibrated 3D contact, and ordered-frame
inspection separate from real-time or repeated playback. A positive suggestion
cannot supply missing coverage or override existing rejected review records.

## Controlled trial

- Hypothesis and failing layer:
- Inputs held fixed; exact change or constraint bundle:
- Budget and stopping condition:
- Frozen metrics/regions/thresholds; acceptable tradeoffs and who chose them:
- Independent or held-out evaluation cases:
- Numeric before/after, worst frames, missing coverage and regressions:
- Visual before/after at normal and slow speed:
- Outcome: retain candidate / reject change / further diagnosis required:
- Reason and next evidence needed (a new run needs a changed hypothesis):

## Skeletal feasibility and conversion evidence

For bone-driven delivery, follow [skeletal delivery](../skeletal-delivery.md).
Mark non-applicable only when the declared delivery contract is not skeletal.

- Frozen motion reference, mesh, skeleton and skin hashes:
- Difficult pose timestamps, selection reasons and action coverage:
- Reused binding/probe evidence, supported motion range and retained failures:
- New independent articulation probes and excluded challenge poses:
- Joint-fit versus binding/shape failure evidence; next layer to investigate:

Keep dimensions independent. Freeze tolerances and regions before comparison;
an improved aggregate cannot waive a failed required region or physical check.

| Dimension / region | Baseline | Candidate | Frozen criterion | Evidence / worst times | Decision |
| --- | --- | --- | --- | --- | --- |
| Whole-surface fidelity / torso | | | | | not_checked |
| Each paw/hand center and orientation | | | | | not_checked |
| Each distal region and connecting collar shape | | | | | not_checked |
| Other sensitive regions / independent probes | | | | | not_checked |
| Contact, clearance, root travel and temporal behavior | | | | | not_checked |

- Selected candidate and reason; failures retained if only a diagnostic:
- Rejected continuation/repair and fidelity-versus-deformation tradeoff:

## Actual-export and presentation evidence

### Agent-assisted finishing, when used

Follow [the finishing policy](../agent-assisted-finishing.md). Assisted provenance
does not itself prevent qualification; the same output quality checks apply.

- Frozen pre-cleanup candidate and hash:
- Defect list, affected limbs/times and declared finishing budget:
- Correction log (time / limb / operation / observed evidence or authored choice):
- Corrected pose count, affected duration, passes and elapsed finishing time:
- User intervention needed; local/remote services actually used:
- Baseline versus corrected whole-clip review and between-key regressions:
- Evaluation frames used as correction inputs (no longer held out):
- Remaining limitations and stop decision:

### Delivered artifact

- Exact export hash; skins, joints, bone tracks, morph targets; duration/time zero:
- Original rest surface, texture, skin influence and bone-length checks:
- Recovery FPS, export sampling, engine import/evaluation rates and interpolation:
- Native and between-export-key sample times, including impacts and boundaries:
- Blender/export error and independent target-engine error against frozen tolerance:
- Engine/version/settings; headless evaluation versus rendered playback coverage:
- Packaging changes or key reduction; parity recheck, size/runtime implications:
- Two-column source/actual-export comparison; driving hierarchy overlay provenance:
- Unobscured dense/skeletal comparison, opposite view and exact visual coverage:
- Crop/timing/scale disclosure; one-shot versus seamless-loop evidence:

## Stage decisions

Use `not_checked`, `needs_review`, `accepted` or `rejected`. Every accepted or
rejected entry needs artifact hashes, evidence, reviewer identity, date and reason.
Distinguish agent review from explicit user feedback. Existing authorization
continues to apply; this record does not create a permission request.

| Stage | Decision | Evidence paths and hashes | Reviewer / date / reason |
| --- | --- | --- | --- |
| Intent and rig preflight | not_checked | | |
| Source action and visibility | not_checked | | |
| Early skeletal transfer / difficult poses | not_checked | | |
| Whole-body skeleton motion | not_checked | | |
| Surface contacts and temporal behavior | not_checked | | |
| Deformation and independent challenge poses | not_checked | | |
| Loop seam or one-shot ending | not_checked | | |
| Export representation and roundtrip | not_checked | | |
| Target-engine native/subframe numeric parity | not_checked | | |
| Rendered target-engine playback | not_checked | | |
| Actual-export visual comparison | not_checked | | |

These rows describe review evidence, not additional CLI stage names. See
[skeletal delivery](../skeletal-delivery.md#completion-and-next-action) for their
mapping to the existing shared review stages. A numeric engine pass cannot supply
rendered-playback or visual acceptance.

## Separate completion results

- Automated technical status and report:
- Visual/action decision, exact reviewed artifacts and reviewer:
- Explicit user feedback, if any (never infer acceptance):
- Delivery decision, exact files, engine/player configuration and limits:
- Generalization evidence (separate from accepting this animation):
- Unchecked capabilities and unresolved failures:

## Decision history and invalidation

- Prior rejected/accepted candidate, hashes and reason:
- Inputs changed since prior review:
- Reviews invalidated by those changes:
- Evidence still reusable and why:
- Current next step:
