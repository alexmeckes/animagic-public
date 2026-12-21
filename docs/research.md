# Research notes (September 2026)

Condensed findings that the pipeline design and the Modal images rest on. Re-verify before debugging a
first deployment; upstream repos move.

## SkinTokens / TokenRig (rig stage)
- Repo: https://github.com/VAST-AI-Research/SkinTokens (MIT). Paper: arXiv 2602.04805. Weights: `VAST-AI/SkinTokens` (HF, ~1.6 GB, not gated).
- Install (README): Python 3.11, `torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0` (cu128), `pip install -r requirements.txt`
  (transformers>=4.57, diffusers>=0.35, lightning, bpy>=4.2, trimesh, open3d, ...), **flash-attn is mandatory** (bf16 + flash_attention_2 hard-coded).
  `bpy` wheel needs glibc 2.39 -> Ubuntu 24.04 base image.
- Weights: `python download.py --model` (two ckpts under `experiments/`, plus Qwen3-0.6B config). Paths are relative to the repo root.
- Inference: `python demo.py --input mesh.glb --output out.glb --use_transfer` (`--use_transfer` re-fits the result onto the
  original file so textures and scale survive). `--use_skeleton` keeps an armature that is already inside the input file.
  `demo.py` spawns `bpy_server.py` on localhost:59876 and must run with cwd = repo root.
- Input: .obj/.fbx/.glb; multiple meshes are concatenated and triangulated. Output: one GLB with armature + vertex groups (4 weights/vertex).
- GPU: >= 14 GB (HF Space uses A10G). No Dockerfile/Modal example upstream.

## R-DMesh (recon stage)
- Repo: https://github.com/Tencent-Hunyuan/R-DMesh (code May 2026). Paper: arXiv 2605.13838. Weights: `JarrentWu/R-DMesh` (1.5 GB)
  **plus `Wan-AI/Wan2.2-TI2V-5B` (34 GB)**.
- Install (README): Python 3.11, `torch==2.8.0 torchvision==0.23.0`, requirements: torchdiffeq, pytorch3d (from source), einops,
  `bpy==4.4.0`, opencv, easydict, diffusers, ftfy, `transformers==4.55.3`, decord, librosa, imageio, peft, flash_attn.
  (We install `eva-decord` because `decord` has no cp311 wheel; `opencv-python-headless` instead of `opencv-python`.)
- Inference: `python test_drive.py --mesh_list m.glb --video_list v.mp4 --rf_exp rdmeshdit --rf_epoch f --num_hops 5 --alpha_hops 0.7 --num_traj 4096 --guidance_scale 1.5 --export --just_export`
  Inputs are basenames under `test_data/meshes` and `test_data/videos`. No camera params, no text prompt; pose misalignment is rectified automatically.
- Video: **first 64 frames at native fps**, center-cropped to square, resized to 256. Fewer than 64 frames asserts. Background must be matted to black.
- Mesh: .glb/.gltf/.fbx; triangulated, transforms applied, **duplicate-position vertices merged** (so vertex order != input; we re-map by nearest rest vertex).
  Training used < 8192 vertices; adjacency is dense N x N.
- Output: `output_videos/rdmeshdit/f/rdmesh/<mesh>_<video>.glb` with 65 morph targets `Frame_0..Frame_64`, de-normalised to the input frame.
- GPU: not documented; Wan 5B + umT5-xxl are loaded -> plan for an 80 GB card. ~10 s per clip once loaded.

## MoCapAnything V2 (evaluated, not used)
- Repo: https://github.com/animotionlab26/MocapAnything, weights `kehong/MoCapAnythingV2-weights`.
- Rig input is **FBX only** and needs a second FBX containing a motion clip plus a `examples/custom_rig/run.sh` prep step;
  "not yet validated on Mixamo, Maya HumanIK or hand-built Blender rigs"; 301-frame cap; BVH root translation is always zero;
  frame time hard-coded to 1/30. Replaced by the local LBS skeleton fit (`animagic/stages/fit.py`), which consumes the R-DMesh
  4D mesh directly and whose residual is the routing metric. Could be re-added as an alternative `fit` source later.

## Video generation (fal.ai, one client for everything)
- Gemini Omni Flash 1.1: `google/gemini-omni-flash/v1.1/reference-to-video` (`prompt`, `image_urls` <= 10, roles bound in the prompt as
  `<IMAGE_REF_n>`, `aspect_ratio` 16:9|9:16, `resolution` 360p..4k, `duration` 3-10) and `.../image-to-video` (`image_url` first frame,
  optional `end_image_url`). No seed / negative prompt. Pricing per second: 360p $0.03, 720p $0.10, 1080p $0.15, 4K $0.30.
  Also on the Gemini API as `gemini-omni-1.1-flash` (Interactions API) with `<FIRST_FRAME>`/`<LAST_FRAME>`/`<IMAGE_REF_n>` tags.
- MiniMax H3 / H3 Max: `minimax/h3/reference-to-video` (`reference_image_urls` <= 9, refs cited as "Image 1"), `minimax/h3/image-to-video`
  (`image_url`, `end_image_url`), duration 5-15, resolution 480P/768P/2K/4K (2K/4K are upscales), `seed` supported. H3 Max: 480P/768P only.
  Pricing per second: H3 480p $0.05 ... 2K $0.13; H3 Max 768p $0.08. Direct API: `POST https://api.minimax.io/v2/video_generation`, poll
  `GET /v2/query/video_generation/{task_id}`.

## flash-attn prebuilt wheels (avoid a 30-minute compile)
`https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl`
`https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl`

## RunPod (pod backend)
- Images: `runpod/pytorch:1.1.0-cu1281-torch280-ubuntu2404` (CUDA 12.8.1, Ubuntu 24.04, Python 3.9-3.13 preinstalled,
  `python` -> 3.12, CMD `/start.sh` which sets up SSH from `PUBLIC_KEY` and ends with `sleep infinity`).
- SDK: `runpod.create_pod(name, image_name, gpu_type_id, cloud_type, ..., volume_in_gb, container_disk_in_gb, docker_args,
  ports="8000/http,22/tcp", volume_mount_path, env={...}, network_volume_id)`. `docker_args` overrides CMD and is
  interpolated into the GraphQL mutation **unescaped: no double quotes allowed**. Max 50 env vars per pod.
- Proxy: `https://<pod-id>-<port>.proxy.runpod.net`; Cloudflare enforces a 100 s per-request limit (hence async jobs).
- GPU ids / on-demand $ per hour (community / secure): `NVIDIA A100 80GB PCIe` 1.19/1.59, `NVIDIA A100-SXM4-80GB` 1.39/1.59,
  `NVIDIA H100 PCIe` 1.99/2.89, `NVIDIA H100 80GB HBM3` 2.69/3.49, `NVIDIA L40S` 0.79/1.09.
- Stop keeps `/workspace` (volume disk $0.20/GB/month while stopped); terminate deletes it. Resume can come back with
  0 GPUs when the machine is full; a network volume ($0.07/GB/month) decouples data from the machine.

## CoTracker3 (2D point tracking, used for the skeletal path)
- Repo https://github.com/facebookresearch/co-tracker, `pip install -e .`; checkpoint
  https://huggingface.co/facebook/cotracker3/resolve/main/scaled_offline.pth; `CoTrackerPredictor(checkpoint=...)`,
  `model(video[B,T,3,H,W] float 0..255, queries=[B,N,3] (t,x,y))` -> tracks [B,T,N,2], visibility [B,T,N].
- Installed into the R-DMesh venv on the pod (setup phase 4). 96 frames at 1280x720 with 1500 queries: ~25 s on an A100.
- On the fox ground-truth render: 1.95 px median error on visible points (0.4% of the character height), p90 16 px,
  65% of points visible. Queries must lie on the character at frame 0 (a rest-pose query on a mid-stride first frame
  gave 20 px error from the start).

## Ground-truth comparison (fox Walk, 96 frames, three-quarter camera)
- R-DMesh: 4D mesh vertex error 13.6% of bbox diagonal, reproduces 17% of the motion amplitude, fitted skeleton 47 deg off.
- Tracking + IK: 5.5% / 18 deg with real tracks, 3.8% / 9 deg with perfect tracks (single-view depth ambiguity).

## R-DMesh lever sweep (fox Walk ground truth, 2026-09-08)
| variant | 4D vertex err | motion kept | part rigidity | fitted rot err |
|---|---|---|---|---|
| current (cfg 1.5, hops 5, traj 4096) | 13.6% | 17% | 1.7% | 47 deg |
| cfg 3.0 | 27.6% | 56% | 4.5% | 110 deg |
| cfg 5.0 | 30.3% | 92% | 7.8% | 112 deg |
| --no_jump | 5.4% | 17% | 0.8% | 20 deg |
| cfg 3.0 + --no_jump | 8.6% | 52% | 3.0% | 29 deg |
| tight crop | 13.7% | 18% | 1.9% | 47 deg |
| crop + cfg 3.0 + --no_jump | 8.5% | 52% | 2.8% | 28 deg |
Hybrid: tracking IK + no_jump mesh as 3D prior (w=8): 3.3% vertex error vs 5.0% tracking alone; depth-only prior no better.
