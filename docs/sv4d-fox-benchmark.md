# SV4D 2.0: controlled fox reconstruction benchmark

Follow-up: the [exact-track diagnostic](exact-track-diagnostic.md) found that the
current solver penalties prevent accurate recovery even with perfect observations.
Objective calibration and contact cleanup now precede further correspondence work.

The four generated views improve overall reconstruction on this short Walk clip,
but do not solve the hidden legs. Overall vertex error falls 31%, from 2.338% to
1.615% of the mesh bounding-box diagonal. Hidden-leg error barely changes, from
2.725% to 2.677%, and hidden hind-leg error increases from 2.133% to 2.246%.
No hidden hind-leg surface points survive the generated-view matching checks.
Production defaults remain unchanged.

The experiment follows the [raccoon generation trial](sv4d-trial.md). We used a fox
with known animation so generated observations could be judged against actual 3D
motion, rather than visual plausibility alone. Results are recorded in
[sv4d-fox-results.json](sv4d-fox-results.json).

## Comparison

Local video: `experiments/out/sv4d_fox/review/comparison.mp4`.
Columns: known motion, single-view reconstruction, real opposite view, four SV4D
views. Rows show the source and opposite cameras. The 21-frame sequence repeats
four times for review; repetition is not additional evaluation data.

Errors below are mean vertex distance as percent of mesh diagonal, after shared
refinement and cleanup; lower is better. Hidden means the far/right limbs relative
to the source camera, not a per-frame occlusion classification.

| Observations | Overall | Hidden limbs | Near limbs |
|---|---:|---:|---:|
| Source only | 2.338 | 2.725 | 2.297 |
| Source + real opposite view | 1.417 | 1.955 | 1.669 |
| Source + real opposite, same 21 vertex IDs as generated opposite | 1.564 | 2.614 | 1.370 |
| Source + generated opposite view | 1.741 | 2.636 | 1.784 |
| Source + four generated views | 1.615 | 2.677 | 1.744 |
| Source + four generated views with time reversed | 2.343 | 2.762 | 4.388 |

Reversing only the generated observations removes the overall gain. That supports
useful temporal information in SV4D on this clip; it does not establish exact
synchronization or generalization. The sparse real-view control also beats the
same-count generated opposite view, so query count alone does not explain the
remaining error. The dense real opposite view reduces hidden-limb error by 28%.

The generated four-view result improves hidden front-leg error from 3.160% to
2.994%, while worsening hidden hind-leg error by 5.3%. Source-camera median visible
reprojection error rises from 1.595 to 2.082 pixels, despite better overall 3D
accuracy. Visual review still shows incorrect hidden-leg poses.

## Protocol and correspondence

- Asset: existing fox native `Walk`, 24 bones, 1,728 vertices, 576 triangles,
  one material. Original source and prepared rig have identity vertex correspondence.
- Input: source frames 0, 2, …, 40 from a 24 fps reference, yielding 21 frames at
  12 fps. SV4D emits 10 fps preview files; reconstruction uses corresponding frame
  indices at 12 fps. This is one short clip, not a whole-walk or multi-gait benchmark.
- The known first pose seeds surface queries and calibrates generated cameras.
  Frames 1–20 are reserved for evaluation and never enter correspondence or solving
  as ground truth. This is conditional on a known initial pose, not an end-to-end
  unknown-pose test.
- Source crop/pad/resize and SV4D's additional square padding are represented in
  the camera. The re-rendered first-frame silhouette has 0.9806 IoU with processed
  input; re-rendered ground-truth vertices match exactly.
- Four relative azimuths: 60, 120, 180 and 240 degrees, no elevation change.
  First-frame silhouette scale/translation precedes DIS optical-flow transfer and
  robust PnP. Cameras are frozen thereafter.
- Transfer rejects forward/backward disagreement over 2 px, hue difference over
  11/180, movement over 32 px, and low saturation. Queries are deduplicated at
  2 px. PnP uses a 4 px threshold; final retained residual must be below 6 px.
  At least 12 candidates and 10 PnP inliers are required.
- Initial stricter settings (12 px transfer, 30 candidates and 20 PnP inliers)
  rejected views. They were relaxed using first-frame alignment evidence before
  generated-view reconstruction was scored. This exploratory adjustment and the
  very sparse final matches limit confidence in a single benchmark result.
- CoTracker runs locally on MPS. Standard colour filtering is applied. Explicit
  wrong-part/background rejections are masked out; naturally occluded observations
  retain the existing 0.3 visibility floor. No re-seeding or second tracking crop
  pass is used for this short test. These are experiment settings, not a promotion
  of hard rejection to production.
- All variants use a 300-iteration initial solve, shared two-pass refinement and
  lock cleanup. Source weight is 1; a single second view has weight 0.5; each of
  four generated views has weight 0.25. Inferred root travel is removed for scoring
  against the native in-place reference. The reversed control reverses generated
  tracks, visibility and rejection masks while retaining source observations.

| View | Accepted initial queries | Camera rotation adjustment | Median initial reprojection |
|---|---:|---:|---:|
| Source | 881 | — | — |
| Real opposite | 911 | — | — |
| Generated 60° | 43 | 7.48° | 2.65 px |
| Generated 120° | 15 | 11.03° | 3.45 px |
| Generated 180° | 21 | 3.68° | 1.56 px |
| Generated 240° | 18 | 4.17° | 3.13 px |

Across the 97 generated queries, there are **zero hidden hind-leg points** and
only three hidden front-leg points (two hand, one forearm, by dominant skin weight).
Generated images alter silhouette, volume and tracking colours enough that most
surface correspondences fail. A view showing a leg is insufficient if the solver
cannot associate its pixels with the correct limb.

The next experiment should establish semantic foot/knee/limb correspondences to the
existing rig, then repeat these controls. First measure accepted hidden-limb coverage
and matching correctness; only then evaluate 3D improvement. This result does not
justify enabling generated views by default or declaring the raccoon fixed.

## Execution and validation

SV4D ran directly on the existing RunPod A100, using public upstream commit
`e8cd657656fa5d61688191730d0e03242bf4ed44`, checkpoint `stabilityai/sv4d2.0`,
seed 23, 50 steps, 576-square output, and encoding/decoding chunks of one.
Inference took 381.87 seconds. The pod was stopped and its final status verified
as `EXITED`. The earlier fal catalog search is documented in the raccoon trial.

The calibration identity check recovers a real view against itself with an
8.30e-6 degree camera difference and 1.56e-5 px median residual. The exported
four-view GLB was reimported: 24 bones, 1,728 vertices, 576 triangles, one material,
one animation, 21 finite poses, identity vertex correspondence. Maximum position
difference from the pre-export bake is 8.05e-5 world units (less than 1e-6 of mesh
diagonal). GLB keys occur at 1/12 through 21/12 seconds; Blender's 24 fps import
frames 2, 4, …, 42 match those poses. Export integrity does not imply correct motion.
The final comparison is 1536×768, 12 fps, 84 frames / seven seconds; a final frame
was visually inspected after correcting preview-size rounding in the montage.

## Reproduction

Use `/path/to/animagic`, which contains the original run assets
and environment. The separate Documents checkout does not contain these artifacts.
Preparation, tracking and rendering cache outputs; archive the experiment output
folder before a fresh benchmark to avoid mixing old tracks with new generation.
The cloud runner uses a unique remote output folder to avoid downloading stale
upstream numbered results on repeated generation.

```sh
.venv/bin/python experiments/exp_sv4d_fox.py prepare
ffmpeg -v error -y -i runs/fox/validate/walk_side_high_tracking_shared/gt_video.mp4 \
  -vf 'select=not(mod(n\,2)),crop=800:720:240:0,pad=800:800:0:40:white,scale=576:576,setpts=N/(12*TB)' \
  -frames:v 21 -r 12 -c:v libx264 -crf 16 experiments/out/sv4d_fox/input.mp4
.venv/bin/python -u experiments/exp_sv4d.py --setup --case fox_walk \
  --out experiments/out/sv4d_fox --input experiments/out/sv4d_fox/input.mp4
.venv/bin/python experiments/exp_sv4d_fox.py track
.venv/bin/python experiments/exp_sv4d_fox.py solve
.venv/bin/python experiments/render_sv4d_fox.py
```

Raw tracking diagnostics, cameras, provenance, per-stage metrics, BVHs and meshes
remain under `experiments/out/sv4d_fox/` (ignored generated data). The `solve` command
refreshes cleaned metrics from cached motion without rerunning optimization.
