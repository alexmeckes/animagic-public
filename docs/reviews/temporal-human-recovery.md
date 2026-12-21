# Temporal human recovery: execution attempt and local setup

2026-09-13, Codex agent. Novel-motion video reconstruction on the existing Salvage
fall, with the known Soldier Run as the first control. No new motion was produced.

## Bounded test

Hypothesis: independent temporal GVHMR recovery can separate camera orientation
and gravity-aligned world motion before adapting to the target. This is distinct
from the preceding SAM 3D Body single-image experiment. No rejected SAM poses,
target rig, SkinTokens weights, opening blends or local pose fixes are inputs.

The original LittleFrog hosted demo still returned HTTP 502. A second service,
`https://ryanrudes-gvhmr-demo.hf.space`, exposed a working API at Space revision
`9dfc25765e75bd668076e441f48a05835772dcb6`. One control request was submitted
with static camera, supplied intrinsics, default YOLO/ViTPose/HMR2, no flip test,
native SMPL-X and requested overlay. It failed before inference while loading a
checkpoint: the host received HTTP 401 with an OAuth signature-verification
failure fetching `camenduru/GVHMR/.../gvhmr_siga24_release.ckpt`. The selected
model repo had been `ryanrudes/gvhmr`; the actual failing fetch is retained.
No unchanged request retry or fall submission followed this service failure.

## Prepared inputs and camera

Immutable sources remain `salvage_run_control/reference/source_run.mp4` and
`salvage_goofy_fall/reference.mp4` under `experiments/out`. Source hashes and
prepared-input hashes are recorded. Both were resampled from 24 to 30 FPS using
frame repetition/drop, preserving duration: control 105 frames / 3.5 seconds,
fall 150 frames / 5 seconds. No optical-flow interpolation or source regeneration.

The control intrinsics were reconstructed from the unchanged cached vertices
and the exact camera-construction code in `blender_extract_run_control.py`:
512×288, fx=fy=711.1111, cx=255.3917, cy=136.8520. Projection against Blender's
camera utility agrees within 0.000045 pixels on sampled cached vertices.
The saved camera matrix includes the evaluated camera transform. Static-camera
mode is appropriate for these clips; the fall's actual lens/world-up remain
unknown, and a provider FOV heuristic must not be reported as calibration.

## Local setup completed

- Isolated `.venv-gvhmr`, GVHMR 1.6.1; dependency freeze saved. Existing application
  environment untouched. Separate `.venv-gvhmr-client` for the hosted request.
- Public GVHMR, HMR2, ViTPose and YOLO checkpoints downloaded from
  `ryanrudes/gvhmr`, pinned revision `336150c798625df08c2249ff5c1179b737fca5b5`.
  All four exact sizes and SHA-256 hashes match the Hub LFS metadata (~5.56 GB).
- `pip check` passed. GVHMR, torch, timm, smplx, ultralytics and pycolmap import.
  Torch reports Apple MPS available. These are setup checks, not successful GPU
  model execution or proof of full numerical compatibility.
- The library's own `ensure_body_models(auto=False)` confirms the remaining
  missing input: registered `smplx/SMPLX_NEUTRAL.npz`. No such model or archive
  was found in the searched Downloads/Documents/cache locations, and no MPI
  credential environment variables were configured.

GVHMR and the body models carry research-use restrictions; this remains an
isolated evaluation, not a production/commercial backend promotion.

## Resume

The licensee must obtain the SMPL-X body model from the official
[SMPL-X download page](https://smpl-x.is.tue.mpg.de/download.php), which requires
registration/login. Put `SMPLX_NEUTRAL.npz` under
`experiments/out/temporal_human_recovery/body_models/smplx/`, or point
`GVHMR_BODY_MODELS` at an existing root containing `smplx/SMPLX_NEUTRAL.npz`.
Native SMPL-X inspection avoids requiring a separate SMPL model just for rendering.

```sh
.venv-gvhmr/bin/python experiments/local_temporal_human_recovery.py preflight
.venv-gvhmr/bin/python experiments/local_temporal_human_recovery.py run control
```

The preflight was exercised; the local inference branch is prepared but untested
because the body model is absent. Review the control's camera/world motion and
timing before running `run fall`. Preserve raw predictions and inspect the canonical
body from source and orthogonal views before any target transfer. Do not substitute
single-image smoothing if temporal execution remains unavailable.

## Evidence and decisions

Evidence root: `experiments/out/temporal_human_recovery/`. `protocol.json`, hosted
source/configuration, control submission/session/error, source hashes, calibration,
prepared-media metadata, `local-preflight.json`, `local-smoke.json`, dependency
freeze and `checkpoint-verification.json` preserve the setup and failed attempt.

Technical execution: hosted inference unavailable; local setup checked and
awaiting the registered body model. Whole-body motion, source fidelity, world
orientation, contacts, deformation, ending and engine playback are **not_checked**.
No candidate animation or delivery acceptance. No new user visual feedback.
The earlier animation rejections remain controlling and unchanged. No paid GPU
pod was provisioned or left running. No generalization claim or solver default
change. Next required input is the registered body-model file.
