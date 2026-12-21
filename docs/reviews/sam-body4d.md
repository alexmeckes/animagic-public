# SAM-Body4D: CUDA trial and body-motion review

2026-09-13. User direction: “We should use Sam body 4d.” Codex agent setup review.
Novel-motion video reconstruction remains the workflow path, and Salvage's natural
fall remains the target. GVHMR and Uthana are not the active experiment.

**September 14 outcome:** official checkpoint access works, and both the known
human run and unchanged Salvage fall completed on the A100. The fall follows the
broad action in the source-facing view, but is **rejected for target transfer**:
opening arms spread into incorrect depth and the landing remains poorly oriented
in the reference-camera-aligned view. No SkinTokens prediction or target transfer
ran. The GPU was stopped after 84.2 minutes of setup, inference and verification;
the 150 GB volume retains checkpoints, results and the verified runtime archive.

**Follow-up:** the [three-pose camera calibration](sam-body4d-calibration.md)
completed 48/48 frames on exact Salvage renders. Masks overlap truth by about 99%,
but focal estimates are 29–35% low and substantial articulated errors remain
after camera/world conversion. A diagnostic rigid rotation cannot fix the reach.
The next test is supplying exact intrinsics before body inference; no additional
fall inference or target transfer is justified by the calibration results yet.

## Results

September 14: the known human control completed on the A100. All 84 native
24 FPS frames produced finite body outputs. Three amodal-segmentation calls ran;
RGB completion was enabled but not triggered. Agent inspection of synchronized
source/camera-side/orthogonal samples finds recognizable running and alternating
limbs, sufficient for a follow-up **pose** diagnostic. Raw global motion is not
accepted: predicted camera translation jumps up to 1.077 m per frame and focal
estimates vary from 725.36 to 917.06 pixels. No floor/contact or independent 3D
truth checks have passed. Review evidence and hashes are in
`experiments/out/sam_body4d/control/workflow-review.json`. Salvage's unchanged fall
then completed with the same model configuration and local runtime copy.

| Case | Body coverage / timing | Model load through completion, excluding imports | Peak allocated GPU memory | Amodal / RGB calls |
| --- | --- | --- | --- | --- |
| Human run | 84/84 at 24 FPS, 3.5 s | 359 s, including 79 s model loading | 17.29 GiB | 3 / 0 |
| Salvage fall | 120/120 at 24 FPS, 5 s | 384 s, including 58 s model loading | 17.73 GiB | 4 / 0 |

Every saved numeric output is finite. Shape and scale parameters are constant
across each sequence. Source and review videos retain their exact frame counts
and 24 FPS timing. RGB completion models loaded, but the conditional RGB stage
never executed in either clip: these runs do not validate completed hidden-body
imagery. Full measurements, raw-frame hashes and separate technical/visual decisions
are saved under each case's `measurements.json` and `workflow-review.json`.

## Camera coordinates account for part of the apparent lean

The fall's opening torso is 45.54 degrees from **camera-up**, which is not world-up.
The original `side_high` source-reference camera looks down 30 degrees. Its image
and camera-file hashes still match the video-generation protocol, and saturated
foreground silhouette IoU between that image and generated frame zero is 0.983.
Applying that recorded camera orientation leaves 15.78 degrees of opening tilt
(first-24-frame median 12.42 degrees), not 45 degrees. This is a coordinate
conversion, not a pose repair or evidence of model improvement.

The separate `fall/output/reference_camera/comparison.mp4` retains source video,
raw camera-coordinate side view and reference-camera-aligned side view. Raw
predictions are unchanged. The conversion is
`X_world = R_camera @ diag(1,-1,-1) @ (X_body + pred_cam_t) + t_camera`, using the
recorded Blender camera and OpenCV-style prediction coordinates. Holding the
reference camera over the generated video is an explicit prior; independent
camera motion, scale, root placement and contacts remain unverified.

This does not clear the fall: the opening arms still extend out of plane, and
the ending torso is only 54.63 degrees from the reference world-up despite the
source's prone landing. Predicted camera translation can jump 0.463 m in one
frame. Agent review covers synchronized sampled frames and temporal measurements;
native-speed videos are supplied for user review, not claimed as user acceptance.
The earlier rejected opening remains rejected; this trial is not a pure ablation
against the hosted single-image run because setup/preprocessing differ.

Before another inference, separate the camera/world coordinate contract from
remaining out-of-plane pose error using known camera and known pose controls.
Do not repeat this unchanged fall, treat an enabled completion flag as new view
evidence, or fit skin to compensate for rejected body motion.

## Execution scope

Official source cloned under `experiments/out/sam_body4d/source`, pinned at
`21af1020979ef32ddf6be3597ef59a68bad2f1bf`. `sam_body4d_preflight.py` verifies that
revision, hashes both native source videos, saves timing/coverage metadata and
checks actual official checkpoint access without provisioning a GPU.

Executed trial: one known Soldier Run control, then the existing Salvage fall only
if the control is usable. Native 24 FPS timing is retained. Full pipeline means
SAM 3 mask propagation, enabled Diffusion-VAS occlusion completion and SAM 3D Body
MHR reconstruction. Use batch size 32 and an 80 GB CUDA GPU initially; these are
resource choices for this experiment, not quality claims. Upstream benchmarks on
H800 report ~35 GB peak with completion and batch 32 on multi-person examples.
On September 14, the existing
Animagic A100 80 GB pod was resumed for a bounded setup/control experiment.

SAM-Body4D's MHR route does not require the registered SMPL-X neutral file. Native
MHR outputs are the intended diagnostic; do not enable optional SMPL conversion.
No target rig, SkinTokens, rejected SAM keyframe poses or opening blends are inputs.

## Checkpoint access and CUDA setup resolved (September 14)

The user configured `HF_TOKEN` in the ignored local `.env`. Authenticated requests
now pass for all three gated files below. No token is recorded in the report or
experiment artifacts. This resolves access, not inference or motion quality.

The isolated installation lives at `/workspace/animagic_sam_body4d` on the existing
Animagic pod. A first checkpoint download failed with disk quota exceeded on the
100 GB persistent volume; it was expanded to 150 GB without deleting old assets.
Setup and downloads resumed from their saved files after the required pod reset.
The experiment is limited to two hours of setup/control/fall diagnostics, with
the GPU stopped before handoff. Checkpoint revisions are pinned in a manifest.

`experiments/setup_sam_body4d_gpu.sh`, `download_sam_body4d_gpu.py` and
`run_sam_body4d_gpu.py` implement the isolated setup and diagnostic adapter.
Upstream dependency metadata has incompatible NumPy/OpenCV requirements; the
setup constrains NumPy to 1.26.4 and OpenCV to 4.11. No motion corrections are
introduced by that packaging change.

The first dependency resolution followed upstream's unpinned MoGe URL to MoGe 3
(`74fbce0`), which requires NumPy >=2 and adds unrelated refinement dependencies.
Installation was stopped before inference. Pin MoGe 2 at
`925b8ed835a7a9cdb7578ba15c658a0afc969030`, the parent of the MoGe 3 update, and
retain NumPy/PyTorch constraints across all install commands. The worker omits
the unused ViTDet initializer because frame-zero subject boxes are supplied and
the body stage receives SAM3 mask-derived boxes. This does not replace any body,
FOV, segmentation or completion network.

Installation completed, but the first import check found missing TorchVision
subpackages after the earlier quota interruption. TorchVision 0.22.1+cu118 and
TorchAudio 2.7.1+cu118 were reinstalled without reusing the affected cache.
`smoke_sam_body4d_gpu.py` checks actual CUDA operations, TorchVision NMS, model
imports and an EGL mesh render without learned inference. Save its stage timings
and failures separately from animation inference.

The broader RECORD audit then found omissions in CUDA runtime/cuSolver, Triton,
NetworkX and setuptools. Reinstalling those exact versions without the affected
cache leaves **zero missing recorded package files** in the repeated audit
(37,631 files seen). This is a presence check, not a content-hash verification.
The first repaired smoke also exposed a missing EGL system library after the pod
reset; install libegl1/Mesa for headless rendering. Diffusion-VAS's `dtype` keyword
was corrected to `torch_dtype`, which its pinned Diffusers 0.29.1 actually reads,
so the upstream-requested float16 loading is applied.

The first setup built packages on the persistent network filesystem; a separate
PyOpenGL wheel build on local scratch completed quickly while preserving its wheel
on the persistent volume. Future setup uses local scratch for UV download/build
cache and copies the installed environment to the persistent volume. This cold
setup change has not been timed in a fresh end-to-end installation.

The full CUDA/import/render smoke check passed in 360.3 seconds from the network
volume, and 31.8 seconds from a local copy of the same environment. Creating that
copy took 9m17s, so the reduced import time alone is not a cold-start improvement.
The verified local environment was packed as a single 3.43 GB persistent archive.
A same-session checksum-verified restore took 63.0 seconds and passed the complete
smoke check in 18.9 seconds. `cache_sam_body4d_runtime.sh stage` restores only into
an absent local runtime, preventing overwrite of an active environment. Reuse
requires the same Linux/Python 3.12 base runtime and system EGL libraries;
fresh-pod boot time remains unmeasured.

Historical access failure, now resolved:

The three required official file requests previously returned HTTP 401 `GatedRepo`:

- `facebook/sam3`: `sam3.pt`;
- `facebook/sam-3d-body-dinov3`: `model.ckpt` and `assets/mhr_model.pt`.

These files require approved access to [SAM 3](https://huggingface.co/facebook/sam3)
and [SAM 3D Body](https://huggingface.co/facebook/sam-3d-body-dinov3).

Hosted alternatives were inspected: `rachietaar/sambody4d` is stuck starting with
a config timeout; its UI companion is paused. `Dhakshata/Sambody4d` serves a UI,
but its checked-in wrapper calls `.read()` on Gradio's default filepath input and
references an absent `sam-body4d` checkout. It also selects the last output across
jobs, so it would not establish our input/output provenance. No video was submitted
to these unqualified wrappers. The hosted source/config/status evidence is saved.

## Adapter changes exercised by the control

The upstream offline initializer starts automatic MP4 detection at frame 10.
Preserve frame zero and the whole opening in the adapter and reject missing
coverage explicitly. A detected box is a subject selection, not a joint observation.
Source detector failure must not silently accept an unrelated or full-frame body.

The final preview helper defaults to **25 FPS**. Rebuild review video at the
source's **24 FPS**, and verify frame count/duration against the source. The earlier
GVHMR-specific 30 FPS preparation is not a requirement for SAM-Body4D.

Preserve raw masks, completion images, stable target IDs, missing frames, MHR
pose/shape/scale, predicted camera parameters and meshes before visualization.
Upstream PLY + focal JSON alone does not provide a complete skeletal-motion record.
These adapter changes completed a full control inference. The subject boxes select frame-zero identity only;
no previous reconstructed pose or character rig is supplied.

## Acceptance and remaining uncertainty

Review native-speed source agreement and a second body view across opening,
first step, reach, landing and ending. Record benefits and regressions against
the rejected single-image opening, including depth lean, hidden limbs and timing.
Frame-wise camera estimates and coherent meshes do not establish gravity-aligned
world motion, floor contact or a usable animation. Occlusion completion is inferred
content and must remain labeled as such. A known running control is not fall truth.

Technical status: access, installed-file presence, runtime smoke, archive restore
and both inferences passed. Control poses were usable for the follow-up diagnostic;
the fall is rejected for transfer and global motion is not approved. Contacts,
target deformation, ending,
export and engine playback are **not_checked**. No target transfer, production
backend integration or user visual acceptance. Prior rejections remain.

Recheck after login:

```sh
.venv/bin/python experiments/sam_body4d_preflight.py
```

Evidence: `experiments/out/sam_body4d/{protocol,checkpoint-access,hosted-preflight}.json`,
the pinned upstream checkout, saved job logs and the hash-bound control review.
Next: qualify camera/world alignment and out-of-plane pose recovery against known
controls before any new inference or target transfer.
