# Bone-driven animation delivery

Required process for a requested skeletal/game animation, adopted 2026-09-17
from the [dog hurdle conversion](reviews/dog-actionmesh-hurdle-skeleton.md).
Use with the [main workflow](animation-workflow.md) and
[review record](templates/animation-review.md). This applies to both humanoid
and animal targets and both motion paths. These are agent-operated review
requirements; this document does not implement a new automatic pipeline runner.

## Declare the deliverable before fitting

Record the requested representation and the actual representation of each
artifact: bone-driven skin, morph targets, vertex cache, or an explicitly declared
hybrid. For a bone-only deliverable, verify a skin, joint hierarchy, animated bone
tracks and zero morph targets in the exported file. An armature merely present
in the scene is insufficient: it must drive the reviewed character mesh.

Preserve the source video, recovered motion, original-topology dense candidate
(transferred or produced by native mesh input), skeletal fit and export as
separate hash-bound artifacts. A good dense animation is the frozen
reference for conversion quality. Keep original mesh/material provenance and
explicit coordinate, scale, time-origin and root-motion assumptions.

## Check feasibility on the target rig early

Once recovered motion is promising, select a small action-specific pose set
before polishing the full surface sequence. Include the opening, maximum limb
compression/extension, impacts or contacts, and a difficult asymmetric pose when
present. For a jump, crouch, extension and landing are useful examples. Record
exact timestamps and reasons; this set is not evidence for the entire clip.

Inspect the actual joints, pivots, hierarchy and binding. Reuse earlier probe
evidence only for the same mesh, skeleton and weights and within its tested motion
range. New extremes need additional probes; old failures remain failures. Test
isolated limbs and distal-joint rotations for unrelated-leg influence, paw/hand
shape, joint-transition collapse and detached or stretched surfaces.

Freeze the motion target and skin for the first pose fit. Separate failures:

| Evidence | Next diagnostic |
| --- | --- |
| Recovered motion is already wrong | Inspect source, conditioning or recovery before adapting the rig. |
| Joint motion misses the target under fixed binding | Check correspondence, axes, reach, pivots, parameterization and solver progress. |
| Adequate joint motion damages the surface | Freeze motion and test weights/joint transitions with independent poses. |
| Native playback is correct but export differs | Isolate timing, interpolation, skin serialization and engine import. |

These observations select a diagnostic; they do not prove a unique cause. Allow
bounded diagnostic exports even when feasibility fails, labeled accordingly.

## Keep motion and shape gates independent

Declare comparison regions, normalization, timestamps, tolerances, fitting budget
and stopping rule before a trial. Use character/action evidence to set criteria;
do not copy this dog's 3% surface threshold or joint priors as universal defaults.

| Dimension | Required evidence |
| --- | --- |
| Motion fidelity | Whole-surface and regional errors, paw/hand centers and orientations, action timing and range; worst poses as well as percentiles. |
| Local deformation | Each limb separately, rigid distal region and connecting wrist/ankle collar, torso/head/tail where applicable; strain and visible collapse, with independent challenge poses. |
| Physical behavior | Appropriate support, slip, clearance, intersections, root travel and ending/loop checks. Uncalibrated or untested contact remains unknown. |
| Generalization | Held-out poses/actions and saved regressions before changing shared defaults. Unfitted vertices from the same clip are not independent motion evidence. |

Do not average these dimensions into one approval score. A lower surface error
cannot waive failed local shape, contact or visual checks. Retain rejected runs
and their reasons. A continuation needs evidence of unfinished optimization and
a fixed additional budget; inspect its deformation changes before selection.
If all candidates fail, keep the best available diagnostic with those failures
visible. Do not describe it as qualified because it is the least bad candidate.

## Verify the delivered file and its interpolation

Reimport the actual skeletal export. Verify representation, original surface and
texture correspondence, skin influences, duration, time zero and bone lengths.
Compare exported playback with the intended fitted motion at native keys and
intervening timestamps, especially near impacts, fast rotations and boundaries.

Repeat in the target engine using the imported joints and skin. Record engine
version, importer settings, interpolation, export sampling rate, evaluation rate,
sample times, tolerances and exact artifact hashes. Include samples between the
exported keys as well as original recovery keys. Record headless transform/skin
evaluation and rendered playback as separate evidence; neither establishes
contact, collision or gameplay blending without those checks.

If serialization/interpolation is the failing layer, preserve the failed file
and fix packaging without rerunning recovery or altering accepted motion. A
denser bake is one bounded option. Revalidate after resampling or key reduction,
including subframes, file size and relevant runtime cost. The dog's 192fps bake
is a case-specific parity workaround, not a shared sampling default. Baking does
not recover extra motion evidence, smooth the action or repair bad poses.

## Show what was actually delivered

For AI-video comparisons, use two synchronized columns at readable character
scale: source video and the actual exported bone-driven character. Identify AI
footage explicitly. Show the driving armature's actual joint hierarchy, projected
from that same playback; identify an x-ray overlay as such. Do not render a dense
morph candidate while labeling it as the skeletal result.

Keep an unobscured same-camera dense-versus-skeletal comparison to expose transfer
losses. Review the opposite side too. Record cropping, timing alignment, source
versus display FPS, and whether the animation is a loop or one-shot. Repeated
GIF playback does not establish a seamless animation loop.

## Completion and next action

Keep separate decisions for early rig feasibility, full motion, deformation,
physical behavior, export parity, rendered engine playback and visual acceptance.
Attach current hashes and reviewer identity. User acceptance is recorded only
when explicitly given. Missing evidence cannot pass a stage.

The existing shared review stages remain `source`, `motion`, `deformation`,
`playback`, `engine` and `visual`. Attach early-transfer evidence to `motion` and
binding/probe evidence to `deformation`; attach representation and engine sampling
to `engine` and the actual-export comparison to `visual`. The expanded Markdown
template adds evidence fields, not new supported CLI stage names. Case scripts
still need to supply measurements; these requirements do not automatically
instrument every experimental route or invalidate historical reports in place.

For the current dog, keep the repaired dense target and selected skeletal
diagnostic frozen. The next substantive test should isolate crouch/landing
transfer errors in the rig, binding or kinematic fit. Additional video generation
or unchanged GPU recovery does not address the measured conversion failure.
