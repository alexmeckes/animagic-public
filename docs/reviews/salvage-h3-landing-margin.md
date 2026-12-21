# H3 landing: framing margin and arm correspondence

**2026-09-12 — framing fixed; coarse hand-region continuity retained; precise
anatomical landmarks remain unqualified.** This is a controlled follow-up to the
[actual-fall keyframe test](salvage-h3-fall-keyframes.md), supporting the existing
Salvage video-driven reconstruction path.
The later [hand-region fitting trial](salvage-h3-region-fit.md) applies these
regions to the mesh; it reduces hand penetration but regresses source agreement.

## Controlled intervention

One fal request reused landing source frame 53, its prompt, seed 19, 768P output
setting and 0→−45° camera arc with final hold. Only the input canvas changed:
320 pixels added on each horizontal side, 180 on each vertical side. The image
grew from 1280×720 to 1920×1080. Edge replication extends the plain background;
every original pixel is preserved exactly in the central rectangle.

`coordinate_map.json` records translation by (320,180) and the initial-view
pixel-center map to the generated resolution. The larger canvas makes the
character smaller at fixed output resolution, so sampling detail is a tradeoff.
It does not correct source-camera elevation or provide new floor geometry.

Request: `01a09687-fb8a-7b83-aa44-804205dfa030`.
Output: 1344×768, 124 frames at 24 FPS, 5.1667 seconds. Provider denoising time:
3.2925 seconds, not an end-to-end latency benchmark. The expanded prompt retains
a frozen prone pose and ground contact. Image-dependent expansion changes its
wording, so this is a test of the complete padded-input intervention.

Only one fal generation and local padding, coverage, optical-flow and regional
checks ran. No new SkinTokens, neural motion recovery, remote tracker, 3D fitting,
Blender animation export or engine playback ran. Previous rejected candidates
remain unchanged.

## Results

| Check | Before | Padded candidate |
| --- | ---: | ---: |
| Foreground within 2 pixels of image border | 87/124 frames | **0/124** |
| Foreground touching exact border | 81/124 frames | **0/124** |
| Minimum foreground-to-border distance | 0 px | **72 px** |
| Late-hold normalized shape overlap | 0.993 | 0.912 |

Both hands remain visible in sampled views and the prone pose remains
recognizable. The improved framing does not fix every aspect: late-hold shape
stability regresses, the new camera is uncalibrated, and hidden colors/geometry
remain generated interpretations. The new view reveals a yellow far-upper-arm
region; colored regions cannot be assumed to retain actual mesh vertex IDs.

### Arm correspondence check

Seven existing source landmarks were mapped into the padded first view: near
upper arm, elbow, wrist and palm; far elbow, wrist and palm. The far shoulder
was absent from the source annotations and remains unknown. These labels are
coarse anatomy/surface proxies, not exact skeletal joint centers.

Before running or viewing the tracker, Codex annotated the corresponding coarse
anatomy in raw generated frames 0, 40, 80 and 123. Source-side L/R labels inherit
the previous source-camera assumption. Local pyramidal Lucas–Kanade flow then
tracked the original points, with forward/backward, boundary and foreground
checks and no reinitialization or manual corrections.

- All seven tracks pass their local flow checks on all 124 frames. Initial-view
  alignment passes all seven coarse-label checks.
- **0/21 later coarse-landmark comparisons meet the chosen tolerance** (16 px
  for joints, 12 px for palms at reference width 1360, scaled to actual width).
  Per-landmark maximum discrepancies range from 23.3 to 41.3 pixels.
- This does **not** prove left/right swaps or a failed optical-flow algorithm.
  Inspection shows points remaining on the expected colored limb regions.
  Tracking a projected surface feature and estimating an anatomical center are
  different tasks; manual annotation uncertainty also contributes. Preserve the
  failed numerical comparison without presenting these annotations as 3D truth.
- A separate **post-hoc** blue-hand-region check finds the two palm tracks in
  distinct hand components in **124/124 frames**. Contours were inspected at the
  four selected frames. This supports coarse regional continuity in this clip,
  not exact joint positions, material-point identity or generalization beyond
  this tracking texture.

The hand-region check uses HSV H106–132, S≥75, V≥60, a 3×3 closing operation and
the two largest components of at least 100 pixels. It does not replace or change
the earlier landmark tolerance test. Neither the missing far shoulder nor the
hidden leg chains become observed because hand tracking succeeds.

## Review and artifacts

Reviewer: Codex, agent, 2026-09-12. Inspected input preview, raw/grid frames,
before/after sheet, arm overlays and hand-region contours. Videos decode fully;
continuous playback and explicit user acceptance are not claimed.

Directory: `experiments/out/h3_landing_margin/`.

- `comparison.mp4`: full original and padded outputs side by side; no crop hides
  the original clipping failure.
- `arm-review.mp4`, `arm-sheet.jpg`: fixed enlarged crop for correspondence
  inspection only; dots are tracked points, rings are independent coarse labels.
- `hand-regions.jpg`, `hand-regions.json`: separate regional check and limitations.
- `report.json`, `arm-tracks.npz`, `independent-labels.json`,
  `correspondence-protocol.json`: complete outcomes, thresholds and observations.
- `protocol.json`, `coordinate_map.json`: frozen inputs and coordinate mapping.
- `review-hashes.json`, `hand-region-hashes.json`: exact reviewed artifact hashes.

Raw output SHA256:
`866ad66a063ed06bb54f0c752ceb70816df5edb59916be0f9f50d71910b0f3a9`.
Comparison SHA256:
`a90ae90173a343fecf3824dc95b83150b67df67b11299199110750551494ddf6`.

- **Technical:** completed request, exact original-pixel preservation, valid
  coordinate mapping and decodable review videos.
- **Framing subcheck:** accepted on this artifact by Codex, with the above
  hashes, sampled visual evidence and all-frame border measurements.
- **Hand-region continuity:** retain as a limited 2D candidate; no observed
  swap in reviewed frames and separate components throughout the clip.
- **Precise anatomical correspondences:** rejected under this trial's numerical
  test; cause is not isolated between feature/center mismatch and annotation or
  tracking error. Do not feed these points to a solver as exact joints.
- **Overall source/visibility stage:** `needs_review` for reconstruction because
  calibration, full limb coverage and anatomical accuracy are unresolved.
- **Rig, recovered skeleton, contacts, skin deformation, action ending and engine
  delivery:** `not_checked`. No new animation or shared default is qualified.

## Next useful step

Use the separate hand regions and approximate arm connectivity as uncertain
image constraints, while testing anatomical joint estimation against known-pose
renders. Explicitly distinguish a surface point, region center and skeletal
joint. Camera fitting and cross-phase identity checks are still needed before
novel views can help recover a 3D fall. Keep the padding change as a tested
preparation option; a universal 50% margin has not been validated.

Rebuild local review without inference:

```sh
.venv/bin/python experiments/review_h3_landing_margin.py
.venv/bin/python experiments/audit_h3_landing_hand_regions.py
```

`h3_landing_margin.py collect` recovers the saved request. Do not resubmit for
local review. Changed inputs, labels or output bytes invalidate dependent reviews.
