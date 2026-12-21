# Salvage walk: coupled torso posture

**Result: retained posture improvement; whole animation remains `needs_review`.**
The waist's persistent sideways bias falls from −19.24° to −3.23°, while the
previous boot surfaces are exactly preserved. Far-hand source alignment and local
shoulder compression regress. No general solver default is promoted.

## Intent and provenance

Active target: the Salvage deckhand's existing five-second in-place AI walking
video. Path: video-driven reconstruction, with existing SkinTokens rig, patched
weights and saved GPU pose recovery. This trial ran only local CPU fitting and
Blender diagnostic rendering. No new GPU, SkinTokens, fal, video or multiview run.

Baseline: `experiments/out/salvage_walk_crotch_fit/candidate.npz`, with the rig and
weights in the same directory. Candidate and all review artifacts:
`experiments/out/salvage_walk_posture_fit/`. The copied baseline is byte-identical.
`protocol.json` freezes input hashes and the trial budget; `review-hashes.json`
binds the numeric reports, motion, media and implementation to this review.
The user's report of persistent tilt remains recorded against the prior motion;
the current candidate has no user acceptance.

Coordinates remain rig-space Z-up, X lateral, −Y forward, identity armature world
transform. All angles below use that common rest heading; they are not a newly
recovered facing estimate. Motion has 64 keys at 12.8 FPS, inherited source indices
floor(t×120/64), from a 24 FPS source. No loop closure or endpoint alteration.

## Bounded hypothesis and evidence

The existing pelvis is already supported and comparatively level, while the waist
leans and the chest/neck counterbend. Fit Waist, Spine01, Spine02 and Neck global
rotations together, anchored to the **fixed** pelvis. Clavicles follow the chest;
upper joint heads are reattached through exact FK. Head and arm global rotations
stay fixed; their positions consequently move with the reconstructed chain.
All nine lower-body joint heads and global rotations stay exactly unchanged.
This is a coupled torso fit with a supported pelvis boundary, **not a new pelvis
or leg solve**. Skin weights and geometry are frozen.

- Observed: cyan head bounding-box centers; head surface proxy calibrated once
  against the exact neutral tracking render. Previously checked blue hand region
  centers remain approximate surface observations; far hand confidence is lower.
- Inferred: for this straight walk, spine/neck rotations stay near neutral with
  coherent adjacent orientation and smooth temporal changes. Rotation-vector
  bounds are 20° pitch, 8° lateral, 10° yaw. Neutral clavicle/chest relationship.
- Inferred: soft lateral torso/head surface-centroid constraint within boot span
  plus .05 rig units. This is a geometric proxy, not mass-weighted COM or dynamics.
- Unknown: true hidden depth, camera drift, exact anatomical surface identity,
  correct 3D trajectory and physical balance. These priors do not apply to a fall.

One 500-step float64 CPU Adam fit, 17 cubic spline control points per rotation
axis, learning rate .025. No sweep. Frame%4==2 head/hand coordinates are excluded
from optimization, but these are same-video development checks, not independent
3D validation. No mesh-strain objective was used to suppress motion.

## Before and after

| Measurement | Previous | Torso fit |
| --- | ---: | ---: |
| Waist signed lateral mean | −19.24° | −3.23° |
| Waist absolute lateral peak | 27.45° | 7.32° |
| Waist-to-neck signed lateral mean | −7.81° | −4.48° |
| Waist-to-neck absolute lateral peak | 16.50° | 7.56° |
| Skinned hip-to-head lateral peak | 8.63° | 4.85° |
| Waist forward mean | 7.17° | 0.75° |
| Peak torso/neck angular speed | 396.45°/s | 35.74°/s |
| Excluded-frame head error | 8.91 px | 4.84 px |
| Worst head error, all frames | 23.08 px | 13.93 px |
| Excluded-frame near-hand error | 41.04 px | 32.58 px |
| Excluded-frame far-hand error (4 observations) | 49.42 px | 62.62 px |
| Torso edge stretch maximum | 2.204× | 1.474× |
| Neck/head edge stretch maximum | 1.617× | 1.220× |
| Full mesh edge stretch maximum | 3.091× | 2.448× |
| Full mesh minimum edge ratio, keys | .0853× | .0510× |
| Full mesh minimum edge ratio, 253 samples | .0847× | .0314× |

Chest lateral mean changes from +3.12° to −6.61°: the opposing bends are reduced,
but there is still a smaller persistent bias and the chest approaches the imposed
8° lateral bound. Do not call the result perfectly balanced or posture solved.

The worst key compression is at frame23, edge8529–8531 in the near shoulder.
Its vertices have mixed clavicle/upper-arm weights and erroneous thigh influence;
rest edge .01590 becomes .000811 rig units. No weights were changed to conceal it.
The conservative arm/body side-slab worst margin also worsens on both sides,
although near-arm negative sample count falls. A side slab can reject points that
are safely in front of or behind the belly, so this is not a proven intersection
count. Full collision clearance remains unqualified.

## Preservation and visual evidence

All boot vertices, pelvis and leg skeletons, head rotation and six arm rotations
match the baseline exactly at keys. Local-rotation SLERP plus linear root/FK was
sampled at four subdivisions per interval: 253 samples. Both boot surfaces remain
exactly identical between versions. Minimum L/R floor heights are unchanged at
−.0002627 / −.0002727 rig units; neither crosses −.005. Existing contact/belt and
far-foot fidelity limitations remain. Bone-length error is below 1e−15 and global
rotations remain proper orthogonal matrices.

Blender imported the existing patched GLB, preserved materials, applied the saved
motion and rendered all 64 keys in the same source and alternate cameras. Each
posed bone head matched the candidate within 1e−5. Original baseline frames were
copied with byte identity checks. The patched GLB's earlier static roundtrip is
reused; this is not a new animated-export roundtrip.

Agent visual review (2026-09-12): source/before/after four-phase sheet, alternate
four-phase sheet, and 16-frame close alternate-view sheet. Torso/overalls lean and
counterbending are visibly reduced; shoulders and neck look steadier. Arm motion
remains asymmetric and is not accepted as fully source-faithful. These are sampled
visual observations, not a continuous-playback review. Four normal/half-speed
MP4s were fully decoded and verified as 64 frames at12.8/6.4 FPS.

Artifacts: `comparison.mp4`, `comparison-slow.mp4`, `other-view.mp4`,
`other-view-slow.mp4`, `dense-front-review.jpg`, `metrics.json`,
`preservation.json`, `subframe-audit.json`, `render-audit.json` and
`media-validation.json`. Reviewer: Codex agent. Exact hashes in the manifest above.

## Stage decisions and next step

| Stage | Decision | Evidence and limit |
| --- | --- | --- |
| Intent / rig preflight | needs_review | Existing patched rig; earlier challenge-pose regressions retained |
| Source / visibility | needs_review | Reused walking source; uncertain far hand and depth |
| Whole-body motion | needs_review | Strong posture improvement; residual chest bias and arm asymmetry |
| Contacts / temporal checks | accepted for preservation only | Exact lower-body/boot preservation across253samples; not physical contact truth |
| Deformation | needs_review | Torso/neck improve; shoulder compression worsens |
| Loop / ending | not_checked | Inherited timing, no seam qualification |
| Animated export / engine | not_checked | Diagnostic motion NPZ and videos only |

Technical status: passed scoped preservation, FK, rotation and media checks.
Delivery: review candidate, not approved export. Generalization: none established.

Next evidence-based change: allow the arms to accommodate corrected shoulder
positions using source-region evidence and actual surface clearance, then inspect
the shoulder's cross-body weights on frozen accepted motion. Keep this torso and
the earlier candidate as immutable comparisons. Do not undo the torso to restore
an incorrect hand anchor, or freeze regional improvements without rechecking the
whole body.
