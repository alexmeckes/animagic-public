# Salvage jump: authored seed versus video fitting

The first jump trial improves source agreement while retaining explicit support
and flight phases. Retain the fitted motion as a review candidate. It is not a
finished animation or a promoted generic solver: surface sliding and deformation
regressions remain. Reviewer: Codex, 2026-09-13; no user acceptance is inferred.

## Intent, source and workflow

User selected a jump on the existing Salvage character to test the authored-motion
plus video-fitting route on a new action. The original 22-bone SkinTokens rig,
weights and material are reused. One new five-second, 720p fal video was generated
from the actual-character neutral render, using
[Gemini Omni Flash 1.1 image-to-video](https://fal.ai/models/google/gemini-omni-flash/v1.1/image-to-video/api).
The exact prompt, first-frame hash and request ID are saved in `request.json`.
This generation used the existing fal account; no new remote motion recovery,
SkinTokens prediction, CoTracker or R-DMesh run occurred.

The video contains one crouch, visible flight, landing and a settled finish, but
adds an unrequested quarter-turn. That deviation was disclosed and retained as a
turning-jump interpretation. Sampled source sheets and the contact neighborhood
are saved; `source-review.json` marks takeoff at source frame 24 and landing at 44,
with approximately ±2-frame uncertainty. Actor yaw versus camera drift is not
independently calibrated. This is an AI reference, not measured 3D truth.

The source and output are 120 frames at 24 FPS, one-shot with an imposed final
hold. World Z is up and character forward is −Y. The fixed render/projection camera
uses the existing `side_high` matrix with a 40 mm lens, matching the seed image.
Distances remain rig units; no independently calibrated physical scale or gravity
is asserted. The jump rotates only during flight and lands in the new direction.

## Controlled trial

The authored seed uses new jump phases, not the fall poses: anticipation, takeoff,
apex, landing, compression and settle. Shape-preserving curves drive root height,
torso lean and arm swing. Bilateral two-bone leg IK preserves fixed ankle targets
during support; foot/toe orientations hold the stance heading. Flight permits
vertical ankle travel and a small leg tuck. Wrists follow the forearms exactly,
carrying forward the alignment lesson without imposing flat palms in mid-air.

Twelve bounded controls cover starting heading, airborne turn, horizontal placement,
crouch depth, jump height, tuck, torso lean, arm backswing/upswing, elbow bend and
landing compression. Source-derived phase times are fixed for this fit. Body shape,
rig and weights remain fixed. The source labels are manually marked visible-surface
proxies (crown, nose, palms and boot/toe surfaces), not automatic detections or
direct bone observations. Their native 1280×720 coordinates and uncertainty are
in `annotations.json`; source overlays allow inspection. Side labels during the
turn and surface-extremum correspondences are inferred.

Budget: one new video, one authored seed, one bounded least-squares fit with
`max_nfev=120`; it converged after 10 reported function evaluations (numerical
derivative evaluations are additional). No random sweep or additional fit ran.
Fit frames: 0, 10, 20, 28, 34, 44, 51, 76 and 119. Held-out frames: 24, 38, 60 and 96.
These withheld observations test this clip, not independent characters/actions.
An initial Euler-array shape error stopped preflight before seed output and was
corrected before the motion protocol was frozen.

The fit optimizes robust projected surface errors, a small parameter-departure
prior and unreachable-ankle residuals. Fixed ankle targets enforce support in the
motion generator; full boot surfaces are audited afterward because skinning can
still move them. No skin-strain objective suppresses the action. The seed was
reviewed before fitting (`seed-review.json`). Several fitted controls reach their
bounds, including crouch, lean, backswing and elbow bend; no bounds were expanded.

## Before / after evidence

| Measure | Authored seed | Fitted jump |
| --- | ---: | ---: |
| Fit mean error, native px | 43.86 | 26.09 |
| Held-out mean error, native px | 47.14 | 27.97 |
| Held-out maximum error, native px | 197.87 | 104.97 |
| Silhouette error, 13 review frames | 0.3124 | 0.2364 |
| Maximum sampled mesh penetration | 0.002675 | 0.002206 |
| Left stance surface height, mean absolute | 0.000266 | 0.000161 |
| Right stance surface height, mean absolute | 0.001204 | 0.001027 |
| Left stance material speed, mean | 0.001485 | 0.001859 |
| Right stance material speed, mean | 0.002466 | 0.003101 |
| Arm edge stretch p99 | 1.1753 | 1.2227 |
| Arm edge stretch maximum | 2.2879 | 2.6720 |
| Leg edge stretch p99 | 1.8467 | 1.7780 |
| Leg edge stretch maximum | 7.1670 | 8.4533 |
| Maximum vertex acceleration | 30.73 | 33.49 |

Held-out mean error falls about 41%; silhouette error falls about 24%. Both boots
clear the floor at every sampled flight frame. Candidate apex clearances are
0.10609 / 0.10534 and minimum flight clearances 0.01290 / 0.01192. Ankle targets
remain reachable, bone lengths are exact to numerical tolerance, and wrist relative
rotations are neutral. Final frames 100–119 are constant.

These are separate from deformation/contact quality: support material speed rises
slightly and worst arm/leg edge strain worsens. Foot speed covers the fixed
bone-selected boot/toe surface, including points above the sole; it is not a
measured pressure contact patch. The source silhouette mask uses color/darkness,
largest-component selection and hole filling, with shadow/segmentation uncertainty.
Full regional and per-frame evidence remains in `metrics.json`.

Sampled visual review covers the seed at frames 20/24/34/51/90 from source and
orthogonal views, and the candidate at apex and landing compression. The jump is
recognizable, wrists remain aligned, and the fit deepens the crouch and arm swing
without erasing the flight or landing phase. Hands still have a fixed finger pose.
Normal and slow videos are packaged and decoded for integrity; continuous visual
playback and independent deformation challenge poses were not reviewed.

## Artifacts and decisions

All artifacts are under `experiments/out/salvage_jump/`: `reference.mp4`,
`default.npz` / `default.blend`, `candidate.npz` / `candidate.blend`,
`authored-preview.mp4`, `fitted-preview.mp4`, `comparison.mp4`,
`comparison-slow.mp4` and `orthogonal.mp4`. Native files contain action `Jump`,
Blender frames 1–120 at 24 FPS. Both native actions were independently reloaded
and checked at integer/half-frame times; inspect the two native-playback audit
JSONs for exact subframe results. Between-frame penetration increases from
0.004756 in the seed to 0.005773 in the fit, reversing the integer-frame improvement;
sampled key checks alone would miss this regression. No GLB roundtrip, engine playback or new scene-wide topology/UV qualification
is claimed. Original binding limitations remain.

The evaluated scene validator reports `pass_with_warnings`: the diagnostic plane
has four open edges, and the original character has 8,158 boundary edges and 4,646
duplicate coordinates. These remain unqualified seam/topology warnings, not newly
repaired geometry (`scene-validation.json`).

| Stage | Decision | Evidence / reason |
| --- | --- | --- |
| Intent / rig reuse | accepted for experiment | Existing asset and frozen rig hashes |
| Source | needs_review | Useful jump; unrequested turn and contact/camera uncertainty recorded |
| Motion fitting | retain candidate | Both fit and withheld source agreement improve; flight retained |
| Wrists | accepted for neutral alignment only | Relative rotation checks; fixed fingers remain |
| Support | needs_review | Small floor error; surface sliding increases slightly |
| Deformation | needs_review | Regional/worst-case strain regressions; challenge poses not checked |
| Ending | accepted for imposed hold only | Constant final samples; natural settle not established |
| Native bake | scoped integrity checks | Reload and subframe audits |
| Engine delivery / generalization | not_checked | Single character/action; no export/engine qualification |

Reviewer for these decisions is Codex, 2026-09-13. `review-hashes.json` binds the
review to exact source, scripts, motion, reports and renders. Technical completion
does not imply final animation approval. Prior fall failures and the user's
rejection of the earlier wrist pass remain controlling for those artifacts.

The useful workflow result is that support encoded in the motion generator can
survive image fitting more reliably than a penetration-only penalty. That claim
is limited to this jump's ankle targets and measured surfaces. Review the new
animation before adding repairs; subsequent deformation work should freeze this
motion and preserve the source/contact comparisons.

Reproduction scripts: `salvage_jump_source.py`, `salvage_jump_motion.py`,
`render_salvage_jump.py`, `review_salvage_jump.py`, `preview_salvage_jump.py`, all
under `experiments/`. Generation resumes the saved fal request; it refuses to
resubmit an uncertain request. Motion preparation and fitting refuse to overwrite
their existing seed/candidate outputs.
