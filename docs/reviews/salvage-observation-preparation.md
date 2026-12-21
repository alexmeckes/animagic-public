# Animation review: Salvage / jump / observation preparation

## Intent and provenance

- Date/reviewer: Codex agent, 2026-09-13.
- Workflow path: video-driven work, preprocessing for the authored-motion route.
- Character/action: same original SkinTokens deckhand and turning one-shot jump.
- Services actually run: local OpenCV tracking, NumPy/SciPy fitting and ffmpeg
  review packaging. Existing video and rig reused; no GPU, fal or new rig job.
- Frozen baseline: `experiments/out/salvage_authored_workflow/candidate.npz`.
- Trial output: `experiments/out/salvage_observation_preparation/`.
- Configuration: `profiles/observations/salvage-jump.json`, 120 frames at24 FPS,
  native1280×720. Source seeds at0,34,76,119;22 points total.
- Reproduce preparation: `animagic prepare-video-observations profiles/observations/salvage-jump.json NEW_OUTPUT`.
- Audit: `.venv/bin/python experiments/audit_observation_preparation.py`.
- Reviewed merge: `experiments/fit_reviewed_observations.py`; exact decisions,
  admitted labels and assisted recipe are preserved alongside the outputs.

## Hypothesis and budget

Sparse reviewed seeds plus bidirectional flow can replace some manually placed
source observations while exposing occlusion/identity gaps. A separate simple
silhouette signal may propose jump timing. One fixed tracking policy and one
assisted fit, maximum120 solver evaluations; no parameter sweep, additional
source generation or expansion of tracking tolerances after seeing failures.

Only22 seed coordinates entered tracking. All48 remaining manual coordinates
were loaded afterward for development evaluation. The original22 reserved-frame
coordinates were excluded from seeding, admitted fit labels and the fit loss. The broader
saved clip and original phase assumptions have been inspected before; this is
not independent generalization evidence.

## Observations and results

- Dense report:22 input seeds,485 proposed frame-points,213 gaps out of720 slots.
  Flow consistency does not establish semantic correctness for those485 points.
- At48 excluded manual references:25 proposed,23 missing,24 within the original
  32px uncertainty radius; mean13.71px, worst46.09px among proposals.
- On24 common available points: flow13.76px versus linear47.46px. This comparison
  excludes unavailable points from both means and preserves missing counts.
- Reserved references:12/22 available, mean14.79px, worst46.09px;10 remain missing.
- Left palm:0/9 excluded references tracked; do not infer recovered hand motion.
- Turning nose: one clear drift beyond tolerance at a reserved reference. At fit
  frame44, the proposed point lies on the changing profile edge; rejected during
  visual inspection despite lying within the broad numeric radius.
- Phase estimates: takeoff30 vs24, apex37 vs34, landing41 vs44. All reviewed values
  fall outside the proposed ±2-frame windows. Settling97 is a final image-activity
  threshold, whereas76 is an authored recovery knot; no replacement is accepted.

Source overlays inspected: `review-sheet.jpg` and `admission-review.jpg`, including
fit frames10,20,28,44,51. This is sampled source-point review, not full continuous
motion playback or a new user approval. Exact accepted IDs and evidence hashes
are in `decisions.json`. Twelve proposals admitted; all others remain unreviewed
or rejected. Thirty-six original manual fit points fill the remaining slots.
The22 held-out labels and original recipe timing remain byte-equivalent as data.

## Assisted fit

The admitted points entered the existing recipe-driven fitter with identical
parameter bounds, priors, camera, rig and timing. Ten solver evaluations, with
additional finite-difference residual calls. No new bounds expansion.

| Measure on unchanged evidence | Manual baseline | Assisted candidate |
| --- | ---: | ---: |
| Reserved source mean error, px | 27.9617 | 27.6300 |
| Reserved source maximum, px | 104.9451 | 103.4663 |
| Continuous recipe floor penetration, rig units | 0.00015515 | 0.00015515 |
| Whole-mesh edge stretch p99 | 1.31535 | 1.31387 |
| Maximum edge stretch | 6.92481 | 6.92481 |

Training targets changed, so their fit errors are not a like-for-like comparison.
This small reserved-error difference supports maintaining approximate fit quality
with fewer manual placements; it does not establish a perceptual improvement.
Four parameters still saturate their bounds. Both heading controls pass. Existing
surface/contact/skin problems remain unqualified.

## Stage decisions and limitations

- Technical implementation:52 relevant tests pass (20 new observation tests plus
  authored/workflow/measurement/observation regressions). Known translating
  features, resolution conversion, occlusion stop, blank-feature rejection,
  disagreeing seeds, synthetic jump and stationary negative controls included.
- Source-point admission: agent-accepted for the12 explicit IDs only; source
  tracking as a whole remains needs_review.
- Phase inference: rejected as a replacement for this jump's reviewed timing.
- Whole action/deformation: needs_review. Better metrics do not approve motion.
- Native bake, export playback, target engine and final visual acceptance:
  not checked for the assisted candidate; only diagnostic NPZ/BVH produced.
- User feedback: no acceptance of this new candidate attributed to the user.
- Outcome: retain optional annotation assistance and explicit admission interface;
  no promotion of automatic phases or dense unreviewed tracks into fitting.

## Next evidence

Improve semantic re-identification when palms change orientation or become
occluded, retaining known disappearing/reappearing-feature controls. Replace the
single silhouette floor-row assumption with per-foot support evidence before
changing contact times. More permissive optical flow or broader timing windows
would conceal the failures exposed here. New action/character tests remain needed.
