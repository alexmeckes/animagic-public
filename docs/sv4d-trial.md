# SV4D 2.0 novel-view trial

Follow-up: the [controlled fox benchmark](sv4d-fox-benchmark.md) tests generated
views against known 3D motion. It improves overall reconstruction, but hidden-leg
correspondence remains inadequate.

The September 9, 2026 fal catalog search did not find SV4D 2.0. Searches for
`sv4d`, `stable video 4d` and `multi-view` returned other models; exact lookups of
`fal-ai/sv4d`, `fal-ai/sv4d2` and `fal-ai/sv4d2.0` returned 404. The listed
`fal-ai/stable-video` is SVD 1.1, an image-to-video model with a different purpose.
Search responses are saved under `experiments/out/sv4d/`.

This trial uses the public `stabilityai/sv4d2.0` checkpoint on the existing A100
80 GB RunPod. It does not add a production multi-view provider. Upstream code:
https://github.com/Stability-AI/generative-models ; project: https://sv4d20.github.io/ .

## Input and scope

Use the actual generated raccoon tracking-texture video, starting at 0.5 seconds.
Sample 21 frames at 12 fps, crop a fixed 800-by-720 central region, pad to 800
square and resize to 576 square. No gait-completion result is used as input.
The cropped clip and its hash, source path and settings are in `manifest.json`.

The model settings are the four-view checkpoint, 50 sampling steps,
seed 23 and 21 frames. Requested azimuth offsets are 60, 120, 180 and 240 degrees,
with zero relative elevation. Upstream preprocessing adds its own framing and
writes previews at 10 fps; preserve the input-frame correspondence when comparing
motion. Requested camera poses are conditioning, not verified camera calibration.

This is a consistency smoke test, not a reconstruction accuracy benchmark. We
cannot know the true hidden leg motion in this generated source. Before any
joint skeleton solve, check whether timing, body orientation, limb identity and
shape remain consistent. Do not treat a visually pleasing orbit as proof.

## Running

Run local commands from `/path/to/animagic`. The `--setup`
option resumes the existing pod without running the full Animagic setup, uploads
the setup script and prepared input, and records the background setup job ID.

`setup_sv4d.sh` creates a separate environment at `/tmp/animagic-sv4d-venv` and
stores the public checkpoint under `/workspace/weights/sv4d`. Pin PyTorch 2.8,
torchvision 0.23 and xformers 0.0.32.post2 together; unrestricted resolution pulls
an incompatible newer PyTorch. Existing Animagic environments remain unchanged.
The temporary environment must be recreated if the pod container is replaced.

```sh
.venv/bin/python experiments/exp_sv4d.py --setup
```

The runner waits for setup, generates the novel views, downloads them, and stops
the GPU in `finally`, including on failure. Runtime records remain in
`experiments/out/sv4d/`. Generation and review outcomes are recorded below.

## Setup findings

The first setup resolved a newer PyTorch than xformers supported. A retry with
PyTorch 2.8.0, torchvision 0.23.0 and xformers 0.0.32.post2 passed imports. The
RunPod proxy also briefly returned 404 after reporting healthy during a restart;
the runner now retries idempotent input uploads. These were startup failures, not
motion-quality results. The first completed sampling batch took about 165 seconds.

## Result

The direct SV4D 2.0 run completed. It produced four 576-square, 21-frame videos at
requested offsets of 60, 120, 180 and 240 degrees. Sampling took 333.96 seconds;
whole inference, including model loading, took 402.9 seconds.
The GPU was stopped and its status verified as EXITED.

Sampled frames 0, 5, 10, 15 and 20 show distinct viewpoints and additional visible
legs. Broad step and tail timing appears related to the input. This is more
promising qualitatively than an independently prompted second animation, but
silhouettes change and the background warps with the view. No quantitative
synchronization score, calibrated camera fit or same-skeleton consistency test
has been completed. No reconstruction accuracy improvement is claimed.

The next meaningful test is the known-motion fox: generate views from its source
render, fit one skeleton across views, and compare held-out 3D errors with the
single-view baseline. Keep source-view evidence stronger than generated evidence
and exclude background pixels. Do not enable this as a production default based
only on these previews.

- Comparison: `experiments/out/sv4d/comparison.mp4` (12 fps, repeated four times).
- Individual views: `experiments/out/sv4d/outputs/`.
- Frame review: `experiments/out/sv4d/review_sheet.jpg`.
- Compact record: [sv4d-trial-results.json](sv4d-trial-results.json).
- Rebuild comparison: `.venv/bin/python experiments/render_sv4d.py`.
