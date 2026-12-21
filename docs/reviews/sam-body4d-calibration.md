# SAM-Body4D: exact camera and known Salvage poses

This diagnostic supports the existing Salvage fall. It tests static pose recovery
before another dynamic inference or target transfer. The original fall remains
rejected; the calibration is not an animation delivery.

## Result: reconstruction still fails on known rendered poses

All **48/48 body frames** completed with finite outputs. Agent review of the first
and last frame in source and orthogonal views rejects these reconstructions for
target transfer. The standing arms spread outward, the forward reach bends the
upper arms outward, and the prone torso/legs disagree with known geometry.

| Known pose | Torso direction error | Left / right upper-arm error | Focal estimate error | Mask IoU |
| --- | ---: | ---: | ---: | ---: |
| Standing | 8.5° | 32.2° / 29.0° | −34.6% | 99.1% |
| Forward reach | 13.0° | 54.5° / 51.3° | −34.4% | 99.1% |
| Prone | 22.0° | 27.6° / 20.9° | −28.5% | 98.8% |

Direction/focal values are medians across 16 frames; IoU is mean silhouette
overlap. Exact camera focal length is 1333.33 pixels in every case. These figures
use semantic rig-to-MHR correspondences, with the anatomical limitations below.

The standing torso is 38.4° from camera-up but only 8.5° from exact world-up.
This confirms that coordinate handling explains much of the apparent lean.
It does **not** explain all pose failure: fitting a diagnostic global rotation
to the torso/hip/shoulder axes leaves forward-reach upper-arm errors of **52.8°
and 53.5°**. Arm-to-torso angle errors are also invariant to camera rotation.
This rules out a global rotation as the sole repair, not all effects of wrong
camera intrinsics during body inference.

The known render's projection agrees with Blender within 0.000069 pixel; saved
SAM 3D-to-2D reprojection agrees within 0.000067 pixel. The coordinate conversion
and raw-output interpretation therefore pass these checks. The mask stage closely
matches the source silhouette. The failures are already present in camera
estimation and 3D body inference, before target adaptation or skinning. Imperfect
AI-video generation is not required to reproduce them.

Each clip made one amodal-segmentation call and **zero RGB-completion calls**.
Enabling completion did not add verified hidden-side imagery. Shape/scale
consistency and finite outputs do not qualify reconstructed motion.

**Next bounded hypothesis:** give SAM the exact camera intrinsics before body
inference, using the existing upstream `cam_int` input, and compare against these
frozen controls. Do not change poses, masks, source clips or add pose corrections
in that ablation. An accurately supplied focal length may affect inferred depth;
the current evidence does not establish that it will fix the limbs. Do not retry
the full fall unless the controls improve without hiding another pose's error.

Reviewed comparisons: `comparison-frame-00.jpg` and `comparison-frame-15.jpg` in
the evidence directory. Blue bodies are normalized for torso length and hip
placement for visual comparison; they are not target meshes or retargeted poses.

## Frozen inputs

Three 960 × 540 renders use the original Salvage mesh, materials and binding:
standing with lowered arms, an explicitly authored forward reach, and prone.
Each input is repeated for 16 frames at 24 FPS and submitted separately. This
isolates pose reconstruction and repeat stability; the clips contain no motion.

All poses share an exact camera with the original reference's 30-degree downward
pitch. Framing is widened to include every pose, with zero lens shift and known
intrinsics. The camera is exact for these renders, unlike the assumed constant
camera in the AI-generated fall. The independent orthogonal renders are used only
for review, never supplied as additional model observations.

The old control named `forward_reach` actually spread its arms sideways. Its
draft renders are preserved under `sam_calibration-input-draft`; they were not
submitted. The replacement explicitly points both arm chains forward from an
upright torso. Other poses reuse frozen known articulations.

Blender independently verifies posed bone heads, camera projection, complete
framing and the OpenCV-to-world round trip. Known poses and camera data are
withheld from inference. SAM receives RGB clips and a frame-zero subject box
derived from the render alpha, followed by its own mask tracking.

## Measurement contract

Compare corresponding torso and limb directions between the known Salvage rig
and MHR body landmarks. Their anatomy and proportions differ; these are semantic
direction diagnostics, not exact cross-topology joint or surface error claims.
Report each pose and both arms, source-plane versus depth differences, focal
error, mask overlap and static drift.
H264 decoding changes a small number of pixels between static repeats (mean
absolute channel changes below 0.003/255; maxima 6–12/255). The saved drift is a
static-scene result, not proof of randomness under byte-identical image inputs.

An additional rigid-rotation fit uses only torso, shoulder and hip axes. Arm
directions are excluded from that fit. Its residual arm error and arm-to-torso
angles test whether a global camera rotation could explain the failure. This
fit is diagnostic only and is never applied to the saved predictions or previews.
Synthetic metric checks recover a pure global rotation and retain an independently
changed arm error.

Review previews use the exact camera rotation and a fixed per-clip uniform scale
and translation to compare bodies with different sizes. They do not establish
metric root placement, floor contact or a calibrated pixel overlay.

## Execution and evidence

The existing SAM3 → enabled Diffusion-VAS → SAM3DBody MHR route runs on the
existing A100 pod, with MoGe2 estimating focal length. Record actual amodal/RGB
completion calls separately from enabled flags. No new SkinTokens, target pose
repair, retargeting, binding changes or production default promotion.

The first resumed container restored the cached Python archive in 81.8 seconds,
but the smoke check found missing system EGL libraries before inference. The
failed session and stopped-pod receipt are preserved. The startup script now
checks/installs container system libraries before restoring and smoke-testing the
runtime. Persistent Python packages alone cannot preserve container system libs.
The repaired fresh-container CUDA/import/EGL smoke took 10.8 seconds. First-case
model loading took 183.4 seconds; later cases took 48.5 and 53.1 seconds in this
session. Inference totals from model-load start were 225.2, 102.1 and 103.7 seconds.
Those are observed timings, not guaranteed cold-start latency. Both sessions
together occupied approximately 13.3 minutes; the pod is confirmed **EXITED**.

Evidence directory: `experiments/out/sam_calibration/`.

- `protocol.json`, `truth.npz`, `camera.json`, `render-audit.json`;
- `metric-sanity.json`, `input-review.jpg`, per-pose frozen inputs;
- `bootstrap-failed/`, `runtime-repair.json`, GPU job/status receipts;
- per-pose raw outputs, measurements and reviewed comparisons when completed.

Reproduction helpers: `render_sam_calibration.py`, `prepare_sam_calibration.py`,
`execute_sam_calibration.py`, `measure_sam_calibration.py`,
`render_sam_calibration_results.py`, `package_sam_calibration.py` under
`experiments/`. Input preparation and inference refuse silent overwrite.

Current result: technical execution passed; static reconstructed poses rejected
for target transfer. Dynamic motion, contacts, skin, ending, export, engine
playback and generalization remain unqualified. Review identity is Codex agent;
no user acceptance is inferred. The previous fall rejection remains unchanged.
