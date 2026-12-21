# H3 camera orbits on actual Salvage fall frames

**2026-09-12 — useful exploratory arm views; not yet qualified solver observations.**
Three single-frame orbits retain the broad reach, landing and settled poses.
The landing orbit crops a hand, and hidden geometry, markings and camera
calibration remain uncertain. These are three independent static-pose videos,
not synchronized views of the fall animation.
The [padding and correspondence follow-up](salvage-h3-landing-margin.md) removes
landing-hand clipping while leaving precise anatomical landmarks unresolved.

## Inputs and bounded trial

This follows the [known-pose camera exploration](salvage-h3-camera-exploration.md)
on the existing **video-driven reconstruction** path. The user authorized the
test on the actual fall. One request per frame ran, with no regeneration:

| Case | Original source frame | Source time | fal request ID |
| --- | ---: | ---: | --- |
| Reach | 38 | 1.5833 s | `01a09680-d18e-7a01-bb87-dfa2c91283a4` |
| Landing | 53 | 2.2083 s | `01a09681-41bc-7c20-b021-4d858c0ebec1` |
| Settled | 90 | 3.7500 s | `01a09681-69d0-7d41-9bd9-b7a8c7df6d39` |

Source: `experiments/out/salvage_goofy_fall/reference.mp4`, 24 FPS. Each input is
an unaltered decoded native frame: no leveling, cropping, recoloring or generated
replacement. The original tracking texture and elevated view remain. This tests
transfer to those conditions; it does not reproduce the level-camera control.
A 2D image rotation cannot create an unseen level viewpoint.

All requests use `minimax/h3-max/camera-controls`, 5 seconds, 768P, seed 19,
balanced expansion and a single 0→−45° arc ending at normalized time 0.7, followed
by a hold. The negative direction aims toward the front based on the previous
positive-angle controls. The prompt preserves a motionless rigid pose, original
colors/markings and existing ground contacts. Unlike the white-void control, it
retains the source floor/background. Actual generated camera extrinsics remain
unknown; requested yaw is not calibrated geometry.

Exactly three fal requests plus local extraction and review ran. Existing
SkinTokens work provides project context; no new rig, GPU recovery, tracking,
fitting, skinning, Blender animation export or engine check ran.

## Results and limits

| Case | Observed benefit | Remaining limitation |
| --- | --- | --- |
| Reach | Both arm chains become easier to distinguish; the broad reaching/staggered-leg pose remains recognizable. | Newly revealed torso markings appear invented; exact anatomical side correspondence and hidden joint depth remain unknown. Late hold drifts. |
| Landing | The orbit exposes a frontal view of the lowered head, arms and prone body; no stand-up or recovery action is introduced. | The near hand is visibly cropped during the arc. Both boots cannot be confidently assessed throughout the new view. |
| Settled | Both arms/hands and the face are more visible while the broad belly-down resting pose remains. | Foreshortening and body occlusion still obscure leg geometry. Exact contact patches are inferred; late hold drifts. |

All expanded prompts retain static-scene instructions and avoid anatomical
left/right assignments. The settled prompt calls the pose a crawling pose, but
still explicitly freezes it. Descriptive pose language and texture categories
are generated interpretations, not source annotations.

The first-frame normalized silhouette overlaps are 0.984, 0.985 and 0.984 for
reach, landing and settled. This verifies initial-image agreement, not the
generated unseen geometry. Late-hold minimum silhouette overlap with its first
sample is 0.911, 0.993 and 0.910 respectively. The stable landing hold does not
erase earlier missing hand coverage.

Foreground touches within 2 pixels of the boundary on **87/124 landing frames**
(frames 9–95); 81 touch the exact border. Visual inspection confirms hand
cropping. Reach and settled have no such border flags. Minimum foreground
margins are 34, 0 and 10 pixels respectively. This threshold describes coverage,
not an animation-quality pass/fail score.

Foreground uses saturation/value thresholds on the colored character, largest
component and filled contours. Shape metrics normalize translation and scale,
so they hide framing movement; the separate native-border audit catches clipping.
There is no true novel-view mesh or camera for these poses, and no valid 3D-error
score. No surface feature matcher or joint detector ran. The generated colors
must not be treated as verified vertex IDs or new ground truth.

## Review record

Reviewer: Codex, agent, 2026-09-12; inspected the four-sample comparison sheet and
expanded prompt for each case, plus the worst-border-frame sheet. No continuous
playback review or explicit user acceptance of these outputs is claimed.

Artifacts: `experiments/out/h3_fall_keyframes/`:

- `all-three.mp4`: three source/orbit pairs for review. Left columns are fixed
  original stills; right columns are independently generated camera motions.
- Each case has `input.png`, `arguments.json`, `protocol.json`, `request.json`,
  `result.json`, `generated.mp4`, `comparison.mp4`, `comparison-sheet.jpg`,
  `diagnostics.json`, `review-hashes.json` and `workflow-review.md`.
- `border-coverage.json` / `.jpg`: frame-level clipping evidence.
- `aggregate-review-hashes.json`: combined video, audit script and border evidence.

Raw generated MP4 SHA256:

| Reach | Landing | Settled |
| --- | --- | --- |
| `49c6e8c788267ac30f7c4bcb599aa38b19b65b344c7da06020f9996f760fca94` | `13e5bbc4265e12cfa782bcacfe2ed7acc813fcbe36fd9c5163056ab9cbf73e03` | `a6085138a3260ea4e5ac1db6d5dd9db070eacdde39f8168715965c754f9ef9cf` |

Combined review MP4 SHA256:
`2ec634fe3996ff78627df1eddac36f4b873bd2254bf3d4108a307946b4a0d9ed`.
Input/script hashes are in each frozen protocol; other review hashes are in the
manifests above. Changing those bytes invalidates the associated review.

- **Technical:** three completed requests, 124 frames each at 24 FPS, valid
  diagnostic videos. Provider-reported denoising: 3.334, 3.054 and 3.301 seconds;
  these are not end-to-end latency or billing measurements.
- **Exploration:** retain reach and settled as pose-reference candidates. Retain
  landing as evidence of a framing failure, not an accepted complete-arm view.
- **Source/visibility for reconstruction:** reach and settled `needs_review`;
  landing `rejected` for complete arm coverage due to clipping. No new verified
  3D observations were added to the solver.
- **Rig, recovered skeleton, contacts, deformation, animation ending, export and
  engine:** `not_checked` here. No animation delivery or generalization claim.
- The original rejected fall reconstruction and prior orbit reviews remain
  unchanged. This experiment does not qualify those outputs retroactively.

## Next useful change

First test extra framing margin on the same landing still, preserving the
character pixels and recording any coordinate remap, or test an explicit camera
pullback as a separate change. Then check complete limb-chain correspondence
against the source and across selected phases before using generated views in a
fit. Keep hidden poses as uncertain hypotheses; independently generated orbits
cannot silently become synchronized animation measurements.

Local review is reproducible without inference:

```sh
.venv/bin/python experiments/review_h3_fall.py reach
.venv/bin/python experiments/review_h3_fall.py landing
.venv/bin/python experiments/review_h3_fall.py settled
.venv/bin/python experiments/review_h3_fall.py combined
.venv/bin/python experiments/audit_h3_fall_coverage.py
```

`h3_fall_keyframes.py collect <case>` recovers the persisted request. Submission
guards prevent duplicates; do not resubmit to rebuild local review artifacts.
