# Salvage conditioned SkinTokens: held-out forward tumble

**Trial completed; source and animation rejected.** The source contains a recognizable
tumble and get-up, but the recovered character folds over instead of rotating its
pelvis through the roll. The far arm remains extended, support behavior fails,
and the final pose keeps moving. This is a saved failure case for motion recovery,
not an animation-suite deliverable.

## Actual workflow and provenance

Novel-motion video reconstruction on the same Salvage deckhand. One eight-second
forward ground tumble with root travel, recovery to standing, and a final settle.
One-shot playback; no loop closure.

| Stage | What actually ran |
| --- | --- |
| Rig | Reused saved 22-joint supplied-skeleton SkinTokens prediction |
| Binding | Reused frozen pose-aware four-weight compression; no tumble-specific fit |
| Preparation | Semantic joint renaming and Blender passthrough; exact triangle/corner audit |
| Source | One fal Gemini Omni Flash 1.1 image-to-video request, eight seconds / 192 frames at 24 fps |
| GPU | CoTracker3: full frame, stabilized crop, and backward tracking of reseeded points |
| Motion | Local two-pass reprojection IK; no running exemplar or upright posture prior |
| Contacts | No stationary-foot cleanup; no hand/back contact solver in this trial |
| Additional GPU models | No new SkinTokens inference, R-DMesh or ReCamMaster |
| Export/review | Blender skeletal GLB, retained neutral mesh, roundtrip check, source/side/opposite comparison and slow version |

The rig is `experiments/out/salvage_skintokens_conditioned/conditioned_fit4/rigged.glb`.
Generic joints were renamed using this prediction's saved 22-joint semantic map.
The original binary payload was unchanged by renaming. Preparation preserved all
9,862 triangles and covered all 9,706 source rows; its three extra split vertices
were mapped by triangle corner identity. Maximum weight difference was
1.19e-7; maximum head difference 5.96e-8; hierarchy was unchanged.

Known independent binding failures remained visible through an explicit diagnostic
override. There was no new neural prediction, solver sweep or quality-based video
regeneration. No global defaults changed.

Runner: `experiments/salvage_conditioned_tumble.py`. Review helper:
`experiments/review_salvage_tumble.py`. Outputs:
`experiments/out/salvage_conditioned_tumble/`. Prepared character:
`runs/salvage-conditioned-tumble/`.

`protocol.json` records hashes/settings and infrastructure amendments;
`rig_audit.json` records preparation; `request.json` preserves the provider request
ID; `source_review.json` binds the source review to its video hash. The reference
SHA-256 is recorded there rather than relying on an expiring remote URL.

## Findings

The sampled source frames show crouching/hand support around 0.7–1.7 seconds,
inversion/back roll around 2.0–3.5 seconds, knee-supported recovery around
3.8–5.2 seconds, and upright settling from roughly 5.5 seconds onward. It is a
rough tumble with a heading change, not a textbook forward roll. The plain
background leaves camera/actor rotation ambiguous; generated video is not 3D truth.

Tracking started with 2,105 points and added 1,498 points from seven later frames.
The reseeded pass rejected **72.7%** of its nominally visible observations through
the color filter. `R_Forearm` and `R_Hand` had **no accepted tracking evidence**.
Reseeding from a provisional fit is an inferred correspondence and can inherit
its wrong pose; more candidate points did not establish far-side coverage.

The ordinary reprojection router passed: 0.759% of character image height against
its unchanged 2% threshold. Final median reprojection error was 3.34 pixels
(0.533% of character height). That did **not** establish a correct 3D action.
The pelvis up axis deviated only about **47°** from upright; it never inverted.
Thirty head-below-hip frames were produced through articulation above that pelvis.
This minimal inversion count alone would have been a misleading action check.

On the exact same recovered skeleton motion:

| Region / check | Dense weights | Frozen fit4 weights |
| --- | ---: | ---: |
| Whole-mesh peak edge strain | 553.99% | 552.98% |
| Right-leg peak edge strain | 150.02% | 498.30% |
| Crotch peak edge strain | 150.29% | 498.30% |
| Left-boot peak edge strain | 238.15% | 238.17% |
| Arms peak edge strain | 77.34% | 77.33% |

The original dense binding is not a deformation ground truth. The similar global
peaks do not excuse the substantial local compression regression. These numbers
are diagnostic on rejected motion; they do not isolate how the binding behaves on
a valid tumble. Compression changes peak vertex position by 1.21% of body diagonal.

The retained GLB fails floor penetration, acceleration, foot deformation/contact
and one-shot settling checks. Final-second peak vertex speed is **6.34% of body
diagonal per second**, versus the 1% settled-hold limit. Generic foot-contact
metrics are incomplete for hand/back support, but the visible support/action
failures and absence of full pelvis rotation independently justify rejection.

The standard export also reported vertex-correspondence/roundtrip failures from
mesh splitting. A separate diagnostic export preserves the neutral mesh payload
using the existing helper. Its actual GLB reimport passes roundtrip with maximum
error **0.0001173% of body diagonal**. This removes that export confound; it does
not repair the motion. The ordinary pipeline candidate remains rejected.

## Review decisions

Agent review, 2026-09-11; no user acceptance inferred. Review used synchronized
sampled frames of the actual textured export from both sides, dense/fit4 pose
sheets, a source-camera skeleton overlay and numeric checks. Normal and slow
comparison videos are available; continuous target-engine playback and impact
subframe sampling were not checked.

| Stage | Decision | Evidence |
| --- | --- | --- |
| Rig preflight | needs_review | Saved binding failures; `rig_audit.json` |
| Source action / visibility | rejected by user | Generated fall looks unnatural; earlier agent permission to recover it was too permissive |
| Whole-body motion / contacts | rejected | Incomplete pelvis rotation, extended hidden arm, incorrect support |
| Deformation | rejected | Frozen-motion dense/fit4 report and both-side sheets |
| One-shot ending | rejected | Actual export continues moving in final second |
| Export roundtrip | passed for retained candidate only | `review/quality/report.json` |
| Engine playback | not_checked | No engine acceptance |

Both the pipeline candidate and retained diagnostic candidate have hash-bound
rejection records. `completion.json` reports trial completion separately from
animation acceptance. `review/artifacts.json` pins the delivered diagnostic files.
Main preview: `review/comparison.mp4`; slow preview: `review/comparison_slow.mp4`;
`review/skeleton_overlay.mp4` shows the source-camera skeleton alignment.

## Infrastructure and bounded execution

Two pre-tracking attempts were retained: `attempt_01_setup/` stopped because the
health response omitted the tracker marker; `attempt_02_sync_readiness/` stopped
after the synchronous cold import hit an HTTP 504. No motion recovery ran in those
attempts. An asynchronous readiness job then verified the installed CoTracker
import/checkpoint in 51.8 seconds. No environment rebuild was needed.

The three GPU tracking calls took approximately 49, 49 and 75 seconds. The pod
was explicitly stopped once those saved GPU outputs were complete, before the
remaining local solve/export/review. The successful orchestration attempt took
369.4 seconds including local fitting/export; that is not all GPU time or a fresh
SkinTokens end-to-end benchmark. All three attempts ended with the existing pod
`9863e71m70hkst` in `EXITED` state. A saved first video was reused throughout.

## Source review correction after user feedback

The user rejected the source itself as an unnatural way to fall. The earlier
agent review mistook recognizable action stages and an upright finish for a
believable action. Reproducing this source more accurately would not satisfy the
request. `source_user_feedback.json` records the exact feedback and video hash;
`source_review.json` now blocks further recovery. The prior review is preserved.

The next source should have a clear cause of imbalance, continuous momentum,
believable support transitions and a settle. Separate getting up from the fall
for the initial test. Review the source at normal speed before GPU reconstruction.
Keep this clip as negative evidence, not a positive motion-fidelity target.

## Earlier recovery hypothesis (superseded as the immediate next step)

The completed trial originally proposed: hold this source, rig and binding fixed. Recover a temporally coherent global
pelvis/root orientation through the roll **before** fitting individual limbs.
Add action-phase support for hands, back and feet, and an explicit strategy for
unobserved limbs. Any inferred orientation/contact sequence must be labeled as a
prior and checked against visible evidence; another generated view is not
independent synchronized truth by default.

Reject incorrect global motion before spending effort on binding repairs. After
motion is credible, revisit the dense failures and local compression regressions
separately. Preserve this failed case as a held-out regression: low pixel error,
a head-below-hip count, or a clean file export must not approve a tumble.

The [natural/goofy fall follow-up](salvage-goofy-fall.md) replaces the rejected
source brief and records source acceptance separately from another 3D rejection.
