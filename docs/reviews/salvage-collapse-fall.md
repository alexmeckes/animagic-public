# Salvage authored reach / catch / collapse

The authored seed makes the intended sequence clearer in sampled renders: reach
forward, catch on the hands, bend the elbows and drop the belly, kick the legs,
then settle. Its bounded video fit weakens belly contact and worsens silhouette
matching. Retain both as experiments; prefer the authored seed for reviewing this
motion idea. Neither is approved as a finished video reconstruction or a default.
Agent reviewer: Codex, 2026-09-12. No user acceptance is inferred.

## Contract and provenance

Active target: existing Salvage character, original SkinTokens rig/skin/materials,
forward fall with root motion, five seconds at 24 FPS, source frames 0–119 and a
one-shot ending. World Z is up and character forward is −Y. Blender scene units
are metric with scale 1, but physical character size has not been independently
calibrated; numeric distances below are rig units.

Path: video-conditioned authored motion. Phase poses and controls were scripted
locally, rendered and baked in Blender 5.1.1, then fitted on CPU with Torch. This
is not a retrieved motion-capture clip, a dynamics simulation, or a new GPU/SkinTokens
run. Existing annotations and the fixed source camera are reused. Hidden depth,
camera validity, source identity/shape drift and anatomical hand roll remain uncertain.

Outputs: `experiments/out/salvage_collapse_fall/`. `default.npz` / `default.blend`
are the repaired authored seed; `candidate.npz` / `candidate.blend` are the fitted
trial. Each native file contains action `ReachCatchCollapse`, frames 1–120, with
keys on the original armature. `authored-preview.mp4` and `fitted-preview.mp4`
use a wider 40 mm camera. `comparison.mp4`, `comparison-slow.mp4` and
`other-view.mp4` retain fixed comparison cameras. A filename of “candidate” does
not imply acceptance. Protocols and `review-hashes.json` bind exact inputs,
scripts, reports, review and artifacts.

## Bounded trial

Hypothesis: a forward reach before contact, flexing elbows during collapse and a
delayed leg kick supply motion absent from the prior rigid-lowering family.
Eleven authored phase keys use shape-preserving Hermite interpolation. Twelve
bounded controls adjust heading, placement, travel, timing, hand reach/spread,
collapse height/pitch, head bow, kick and rebound. Analytic arm IK preserves bone
lengths; hand orientation rotates rest fingers from ±X toward −Y. The anatomical
meaning of the assumed palm plane has only sampled visual support.

Budget: one authored seed, one evidence-based authoring repair, then one 160-step
Adam fit from that seed. No random search or further fit. The repaired seed was
reviewed before fitting (`seed-review.json`); permission to fit is an agent quality
decision within the user's task, not animation approval.

The first seed had boot penetration of 0.03723 during settling, forearm penetration
near impact and an unreachable catch target. `seed-v1/` preserves its motion,
native file, script, renders and metrics. The single repair raised settling leg
directions, adjusted final torso pitch, increased hand/elbow clearance and brought
the catch target closer. An earlier tensor-shape implementation error stopped
generation before a seed was saved; it is recorded in `protocol.json`.

The fit uses the original fit landmarks, sampled floor penetration, unreachable
arm targets and a small seed-departure penalty. Source hold-out frames 8, 38, 60
and 105 are excluded from optimization but are reused development checks, not
fresh validation. Silhouette and full mesh measurements are post-fit checks.
There is no positive belly-contact constraint in this fit. This omission allows
the fitter to lift the torso while avoiding penetration.

## Evidence and regressions

Lower is better for these measurements; landmarks use native 1280×720 pixels.
All contact/strain regions and evaluation times are reused across variants.

| Measure | Previous procedural fit | Authored seed | New fit |
| --- | ---: | ---: | ---: |
| Fit landmark mean, px | 61.50 | 104.39 | 71.99 |
| Held-out mean, px | 71.14 | 95.92 | 71.01 |
| Held-out maximum, px | 275.77 | 263.26 | 167.94 |
| Silhouette error | 0.382 | 0.354 | 0.412 |
| Maximum mesh penetration | 0.00370 | 0.00110 | 0.00112 |
| Arm edge stretch, p99 | 1.798 | 1.619 | 1.607 |
| Maximum vertex acceleration | 9.18 | 25.65 | 18.28 |

The new fit improves the seed's landmark placement, but held-out mean is essentially
unchanged from the previous procedural fit and silhouette gets worse. The original
curve baseline remains better on source errors (held-out mean 44.16 px, silhouette
0.196). Both baseline comparisons remain in `metrics.json`; neither is overwritten.

The seed's torso minimum at impact frame 53 is 0.00098 above the floor. The fitted
value is 0.02990; at frame 90 it rises from 0.01476 to 0.04148. `support-audit.json`
records this regression. Torso minima are skin-region proxies, not independent
belly-contact measurements. The authored seed still has imperfect settling and
hand support heights; neither version demonstrates physical equilibrium. Maximum
unreachable target residual remains about 0.005 rig units, with IK clamping it.

Visual review covered seed phase renders 28/38/45/49/53/90 in source/orthogonal
views, source/baseline/seed/fit `mesh-phases.jpg`, the fitted impact/end frames,
and the wider authored impact preview. The reach, forward fingers and bent-elbow
collapse read more clearly than the previous template. The fitted torso floats
higher; the ending remains stiff. Videos at normal and slow speed were encoded
and fully decoded for integrity, but continuous visual playback was not reviewed.

## Validation and decisions

Both saved native actions were independently reloaded and checked at 239 integer
and half-frame times. Maximum integer joint discrepancy is below 1.5e−7 and bone
length error below 2.1e−7. Between-frame penetration remains below 0.00113. Maximum
departure from the linear joint midpoint is 0.00529 for the seed and 0.00267 for
the fit; this is reported, not treated as proof of natural interpolation. Final
frames 110–119 are constant to floating-point tolerance. Native reports are
`default-native-playback-audit.json` and `candidate-native-playback-audit.json`.

The seed's evaluated scene validator reports `pass_with_warnings`: the diagnostic
plane is open; the imported character has 8,158 boundary edges and 4,646 duplicate
coordinates. These have not been qualified as intentional seams. Original packed
texture is present. Rig topology/weights are unchanged; no mesh repair was attempted.
Independent deformation challenge poses, UV distortion, collision envelopes,
engine import and GLB roundtrip were not checked.

| Stage | Decision | Evidence / reason |
| --- | --- | --- |
| Intent / rig reuse | accepted for experiment | Protocol; original rig/skin preserved |
| Source visibility | needs_review | Single source view; hidden motion supplied by authored priors |
| Whole-body seed | needs_review | Clearer action phases, but source mismatch and stiff ending |
| Fitted action / support | rejected | Silhouette regression and weakened torso contact |
| Deformation | needs_review | Lower arm strain; no independent challenge-pose qualification |
| One-shot hold | accepted for imposed hold only | Constant final samples and reloaded native checks |
| Engine delivery | not_checked | Native Blender artifacts only |

These are Codex decisions dated 2026-09-12, bound by `review-hashes.json`.
Technical status: completed with scoped bake checks passing and scene warnings.
Animation delivery/default promotion: rejected pending motion-quality work.
Generalization: unknown. Earlier rejected candidates retain their status.

Next hypothesis: preserve the reviewed support events while fitting image evidence.
Explicitly constrain belly height and hand position/orientation during the catch
and collapse, and reject fits that erase those events. Do not run another optimizer
against the unchanged loss; the current failure is already visible in the support
audit. This is a scoped action prior, not a universal contact rule for every motion.

Reproduction: `salvage_collapse_fall.py prepare`, review the seed generated by
`render_salvage_collapse_fall.py -- default`, record `seed-review.json`, then run
`salvage_collapse_fall.py fit`. The review and native-preview scripts accompany
these under `experiments/`. Preserve the current output directory before reruns;
initial preparation refuses an existing directory and fitting refuses an existing
candidate. `seed-v1/` plus `authoring-repair.json` preserve the authored revision.
