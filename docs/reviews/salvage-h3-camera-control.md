# Salvage H3 Max camera-control test

**2026-09-12 — technical generation succeeded; rejected as reconstruction evidence.**
One frozen-pose orbit preserves recognizable character identity, but does not
establish accurate hidden limbs or a calibrated opposite-side observation.
The later [simpler-arc and level-camera exploration](salvage-h3-camera-exploration.md)
improves the result; this original output's rejection remains unchanged.
Reviewer: Codex, agent visual inspection of sampled frames and comparisons.
No explicit user acceptance of the output, continuous playback review, or engine
review is claimed.

## Intent and frozen inputs

This is an observation preflight for the existing **video-driven fall
reconstruction** path, before temporal tracking, fusion or another recovery run.
It uses the existing Salvage conditioned SkinTokens GLB and the exact saved
`left_step` articulation. The left leg is raised; the right is the standing leg.
This is a controlled asymmetric pose, not a new fall reference or an approved rig.

Local Blender rendered 24 exact yaw views at 15-degree spacing, with the saved
side-high camera, 30-degree elevation, original materials and white background.
The input is the zero-yaw view. Rig, weights and pose were unchanged. The bone-head
placement assertion passed at less than 1e-5 rig units. Complete input/script
hashes and camera matrices are saved in the output folder's `protocol.json` and
`render_audit.json`.

Exactly **one** call to `minimax/h3-max/camera-controls` requested 5 seconds at
768P, seed19, balanced prompt expansion: relative yaw0 →90/hold →180/hold →0,
elevation0, distance1. Time values are normalized0–1. The prompt explicitly
freezes every body part, the lighting and white background. See the
[official API](https://fal.ai/models/minimax/h3-max/camera-controls/api).

Request: `01a0965a-c146-7cf1-920c-93d8ef43919d`.
Only fal generation and local rendering/review ran. No new SkinTokens,
MoCapAnything, RunPod, tracking, fit, skin repair or animation export ran.

## Evidence

Artifacts: `experiments/out/h3_camera_control/`.

- `generated.mp4`: raw fal output, 124frames at24FPS, 5.1667seconds.
- `comparison.mp4` and `comparison-slow.mp4`: fal against the known pose at
  requested relative yaw, sampled from the15-degree bank. **The right panel is
  an illustrative expected orbit, not a calibrated match to fal's camera.**
- `comparison-sheet.jpg`: six chronological comparison samples inspected by Codex.
- `detail-first.jpg`: enlarged generated rear/front views alongside known
  cardinal views; camera differences remain visible.
- `diagnostics.json`, `return-silhouette.png`: descriptive silhouette checks.
- `result.json`: provider timing and complete expanded prompt.
- `review-hashes.json`: hashes of reviewed primary artifacts and review script.

| Region / behavior | Observed | Inferred / unknown |
| --- | --- | --- |
| Character identity | Beanie, shirt, overalls, body type and face remain recognizable. | Recognizability does not verify unchanged geometry. |
| Legs / boots | Generated rear views have a different projected boot configuration from the known high rear view. | Camera elevation/roll differ, so this does not isolate a 3D pose error or validate raised/standing-side identity. |
| Hands / torso / head | These remain broadly recognizable through the orbit. | Exact hidden hand placement, proportions and anatomical correspondence remain unverified. |
| Camera | Around1.5s, the rear view has visible roll and different elevation. At3.25s, the requested180-degree hold shows a front three-quarter view rather than the expected opposite profile. | Actual intrinsics/extrinsics and the provider's trajectory interpretation are uncalibrated. Camera mismatch must not be counted as joint error. |
| Scene | A gray floor/wall boundary appears mid-orbit despite the white-background/frozen-scene instruction. | Background geometry was generated; it is not evidence of the source floor or contacts. |
| Return | The final view approximately restores the source silhouette. | A good return cannot verify the unseen geometry between endpoints. |

The expanded prompt describes a **right raised leg / left planted leg**, reversing
the known control's anatomical side labels. It retains extensive freeze
instructions, so failure cannot be explained by complete removal of those
instructions. The side-label reversal is an observed conditioning error, **not
proof that it caused the rendered geometry or camera differences**.

Post-output descriptive silhouette diagnostics use largest-component foreground
segmentation, isotropic height normalization and translation, then search the24
fixed-elevation yaw views. Median best-bank IoU is0.756; minimum0.658 at1.125s.
These scores include camera/roll/elevation differences and front/back ambiguity;
the winning silhouette yaw is not a camera estimate. No quantitative acceptance
threshold was predeclared and these numbers are not a 3D quality gate.
Source silhouette IoU is0.994 at the first frame and0.958 at the last after
normalization. Translation/scale normalization hides framing changes by design.

Provider-reported inference: **3.3346seconds**. Submission-to-download elapsed
33.97seconds includes local polling delay; it is not a latency benchmark. Saved
endpoint pricing quoted USD0.0125/second, but no actual billing receipt was
retrieved and resolution multipliers were not independently established.

## Review and decisions

Raw output SHA256:
`4dc0fcfe3463d349c83bba1b2889f11df720b844633b7ac2b8ee556e991139cd`.
Comparison SHA256:
`be960759452828c1ecd01d1bfb1afdfcaf2c368bdfed59ed5c481f6086d573b1`.
Other complete input/output hashes are in the two manifests above.

| Stage | Decision | Evidence / reviewer |
| --- | --- | --- |
| Intent / rig qualification | not_checked | Exact diagnostic pose reused; existing rig is not newly qualified. |
| Source and visibility for reconstruction | rejected | Raw output and comparison hashes above; Codex,2026-09-12: camera/scene inconsistency and unverified hidden anatomy. |
| Skeleton / contacts / deformation | not_checked | No recovered motion or skin changes. |
| Loop or action ending | not_checked | Orbit return inspected, but no character-action loop or ending produced. |
| Export / engine | not_checked | Review videos decoded and encoded; no animation export or engine playback. |

- **Technical:** one completed API request, recovered result and valid review videos.
- **Visual/evidence:** rejected for use as motion-reconstruction observations.
- **Delivery:** no new animation delivered; diagnostic videos only.
- **Generalization:** one stylized character and one frozen pose. This does not
  establish that H3 fails every setting, or works on an articulated video.

Retain this failed case. Do not feed its angles into the fall solver or promote a
pipeline default. A changed next hypothesis would first isolate camera control
on this same known pose with a simple single arc, verify the provider's angle
conventions, and address the prompt's anatomical relabeling. Only if that passes
should hidden-leg fidelity be tested with camera-matched truth. This test does
not authorize or execute another generation automatically.

## Reproduction

The original preparation and submission are frozen; **do not rerun `submit`**.
`h3_camera_control.py collect` recovers the persisted request without resampling.
`review_h3_camera_control.py` rebuilds local diagnostics from saved output.

```sh
.venv/bin/python experiments/h3_camera_control.py collect
.venv/bin/python experiments/review_h3_camera_control.py
```

Changing generated bytes or inputs invalidates this review. Rebuilding comparison
videos also requires refreshing their hashes and visual review.
