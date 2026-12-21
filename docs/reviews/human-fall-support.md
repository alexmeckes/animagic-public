# Human fall: residual motion and support review

September 15, 2026. User-approved continuation of the
[clip-camera trial](human-fall-camera.md). The active path is novel-motion video
reconstruction, with Salvage still the intended target. This trial runs locally
after GPU recovery; no new inference, SkinTokens, retargeting or skin repair ran.

## Diagnosis and one bounded intervention

The frozen baseline is `experiments/out/sam_body4d/human-fall-camera/`; the new
candidate is `experiments/out/sam_body4d/human-fall-root/`. The source and all 144
native poses remain fixed. The frame-95-to-96 source optical flow has median
0.46 pixels and p95 2.55 pixels across the person mask. In contrast, recovered
camera translation jumps 0.0696 model units, and articulated joint differences
remain after subtracting their common translation (median 0.0194, p95 0.0491).
This implicates both whole-body position and pose estimation; source flow does
not measure 3D truth or prove that every joint should be stationary.

One preset was tested: five-frame quadratic Savitzky–Golay filtering of
`pred_cam_t` at 24 FPS, with interpolation at sequence boundaries. Every vertex,
joint pose, shape and rotation prediction remains unchanged. Projected keypoints
are recomputed to stay consistent with the changed translation. This is explicit
postprocessing, not a new native SAM prediction. No filter sweep or pose patch.

Checks were recorded before the candidate was built: reduce the frame-96 step
at least 30%; do not increase the sequence maximum; limit projected p95/max
joint shifts to 3/10 pixels, translation change to 0.03 units and normal-to-floor
displacement to 0.01 units. These are diagnostic tradeoffs, not universal quality
thresholds or user acceptance criteria.

## Result

| Measure | Before | Root-only smoothing |
| --- | ---: | ---: |
| Frame-96 translation step | 0.06960 | 0.03585 |
| Maximum translation step | 0.06960 | 0.05525 |
| Translation second-difference p95 | 0.05348 | 0.02300 |
| Sampled silhouette IoU | 0.86488 | 0.86525 |

The targeted step falls 48.5%; the sequence maximum falls 20.6%. All declared
numeric checks pass. Median/max translation correction is 0.00314/0.01865 model
units; projected joint shifts have p95 1.17 pixels and maximum 2.14 pixels.
Silhouette overlap is essentially retained across thirteen samples. Some samples
regress (including frames 24 and 68); this is not an accuracy or generalization
claim. Median translation step rises from 0.00898 to 0.01030, while the p95 and
maximum decrease. Pose jitter is unchanged by construction.

## Support evidence and uncertainty

Full-size source frames 56, 64, 80 and 96 show the hands catching the fall and
feet lifting during settling. Do not pin raised feet. Sole patches are only used
as support in the flat standing phase; a rolled-up sole is not a valid toe-contact
measurement. The right toe is checked separately during the catch.

A single diagnostic floor is fitted to frozen surface patches from standing
frames 0–11 and palm-contact frames 62–67. It is approximately 5.73 degrees from
camera-up. Patch IDs, fit residuals and construction are recorded in
`inferred-ground.json`. The plane is fitted to uncertain predicted surfaces,
not independently calibrated, and is never used to correct the candidate.
Patch contact may change as a palm rolls or a shoe differs from the bare body.

Held-out palm samples 68–75 remain roughly 0.02–0.04 units above that inferred
plane. The near palm during 96–143 has median clearance around 0.029 units.
The toe landmark during 62–67 has median residual 0.070 units. Some body vertices
also cross the inferred plane, with maximum depth about 0.0455 before and 0.0457
after smoothing. These contradictions can arise from pose, contact-patch choice
or plane error; they are not proven world-space penetration or lift measurements.
Moving the entire body down would not resolve incompatible support regions.

The smoothing barely changes these residuals. For example, near-palm maximum
clearance during the ending increases from 0.0360 to 0.0387 units. This is recorded
as a small regression, not hidden by the passing root metric.

## Agent review and decision

Codex inspected matched full-size frames 64, 72 and 96 in source-facing and
orthogonal views with the same diagnostic plane. The catch, bend and prone pose
remain, and the surface/ground disagreement is visible in both candidates.
This is sampled image review; native 24 FPS playback is supplied for user review,
not claimed as fully inspected real-time playback. No user acceptance is inferred.

Retain the bounded root filter as an experimental option, with its displacement
and source-fit checks. Whole-body pose/contact qualification remains incomplete;
there is no Salvage transfer or engine-ready delivery. The next substantive
recovery change needs to solve articulated poses and phase-specific support
together, with explicit camera/ground uncertainty. Do not add more root smoothing
or indiscriminately pin limbs to a guessed floor. Validate such a solver on a
known-motion control before promoting defaults.

## Reproduction and artifacts

`experiments/human_fall_support.py build` freezes its protocol before one local
candidate and refuses to overwrite previous raw results. The generic SAM reviewer
accepts `--ground-plane`, `--framing-case` and `--output-dir` for separate matched
review renders; `human_fall_support.py compare` measures outline agreement and
packages native playback. The original camera-case raw data remains unchanged.

The candidate folder contains `comparison.mp4`, `metrics.json`,
`silhouette-comparison.json`, `inferred-ground.json`, `root-series.json` and a
hash-bound `workflow-review.json`. Its inspection blends contain final static
poses, not baked animations. Technical completion, camera/root improvement,
pose/contact quality and target delivery remain separate decisions.
