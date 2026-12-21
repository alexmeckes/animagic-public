# Beagle running hurdle leap: failed raw recovery

The new hard action failed in **ActionMesh recovery before original-mesh transfer
or SkinTokens fitting**. The revised source completes the hurdle crossing, but
around frame 16 / 2.67 seconds the recovered torso elongates into a flattened strip.
The workflow stopped there. No usable new skeletal animation was produced.

Watch `experiments/out/dog_actionmesh_hurdle_endframe/diagnostic.mp4` or `.gif`:
source on the left, raw recovered surface from two sides on the right. These are
not original-rig panels. The presentation samples the source at the same 31 native
6 fps timestamps; the MP4 repeats those frames at 24 fps without inventing motion.
The GIF repeats a one-shot, not a qualified seamless loop.

## Controlled setup

Same original low-poly beagle and existing 31-bone SkinTokens binding. Selected
novel-motion route: source video → ActionMesh → original-surface transfer → fixed
rig fitting, with review before each downstream stage. Only the first two stages
completed in this attempt; the rig and transfer inputs were copied but never fit.

Action: approach a low blue hurdle, jump forward across it, land front-first and
settle on the far side. A stable standing position was requested for the final
second; minor tail/ear motion was explicitly allowed. A full-body locked camera,
visible floor, generous travel margin and static obstacle were rendered from the
same original mesh. The original mesh and frozen binding were not changed.

The source used `fal-ai/kling-video/v3/pro/image-to-video`, five seconds. The
[fal API](https://fal.ai/models/fal-ai/kling-video/v3/pro/image-to-video/api)
documents `end_image_url`, used for the one controlled revision below.

## Two source attempts, one GPU inference

1. **Prompt/start-image only**, saved in `dog_actionmesh_hurdle/`: the dog jumps
   toward/over the obstacle but moves back and lands on the starting side. All 121
   native RGB frames were inspected in ordered sheets. Source action rejected;
   no ActionMesh run. Local masks were produced during review and retained.
2. **Explicit end-frame revision**, saved in `dog_actionmesh_hurdle_endframe/`:
   identical start image, prompt, character, camera and model; add a rendered final
   image with the dog beyond the bar. This sample completes forward crossing,
   visible flight and front-first landing. The approach includes a long crouch,
   and leg/body settling continues into the last second. It was admitted only for
   diagnostic recovery, with these limitations retained. No further source sweep.

`source-comparison.mp4` / `.gif` shows these sources side by side. The revision is
an observed single-case improvement, not statistical proof of endpoint conditioning.

The new explicit coverage helper ran on both source reviews. Separate requirements
recorded crossing, visible flight, final stance and unknown physical contact. The
second source's settling check is **contradicted**, even though its crossing check
is supported. Unknown far-side contacts are retained. An agent's recorded review
coverage does not verify calibrated 3D contact, and diagnostic continuation is not
source or asset acceptance. No TypeSafe API judgment was used on this action.

## Conditioning and actual GPU work

Cached local BRIA alpha on 31 uniformly selected source frames, at exact 6 fps.
A fixed blue-color exclusion removed the deliberately blue static hurdle; all 31
resulting masks were inspected, with original BRIA masks, exclusion counts and
input hashes preserved. No per-frame recentering or temporal cleanup.

Read-only inspection of the installed upstream image processor confirmed shared
sequence cropping (`independent_cropping=False`). This keeps input travel visible;
it does not establish that the model can reconstruct it correctly. The local
`actionmesh-pipeline.py` file is a truncated remote console excerpt, not a complete
source snapshot. The smaller image-processor and video-input excerpts were also
saved as diagnostic references, not executed replacements.

One ActionMesh run: seed 44, default 100/30 inference steps, 31 poses, about 19,989
vertices and 39,974 triangles. Only deformation arrays were saved remotely, then
retrieved before stopping the pod. Input hashes match the run receipt.

| Timing | Seconds |
| --- | ---: |
| Pod/agent startup | 34.3 |
| Model loading after worker imports | 222.9 |
| Inference | 261.7 |
| Total pod session, including imports/download/stop | 809.1 |

Startup was still slow overall. A read-only process snapshot showed filesystem
waiting (`fuse_get_req`) during startup/loading. This identifies an observed wait,
not a complete performance root cause. No infrastructure restart or inference retry
was performed. Final pod state: **EXITED**.

## Failure evidence and stopping decision

All 31 raw poses were reviewed from ±X, with the 121-frame source review available.
The opening is recognizable; the main leap begins; severe torso elongation appears
around 2.67 seconds and persists after landing. The source keeps compact body
proportions. Measurements of the raw arrays corroborate the visual failure:

- Final full-mesh fore/aft extent: **2.11×** the opening extent.
- Distance between two fixed rest-space torso surface slabs: **4.82×** the opening
  distance. These are mesh regions, not recovered anatomical joints.
- Final edge log-strain p95: **2.019**, relative to the raw first pose.

Raw mesh-mean movement is contaminated by this deformation; it does not prove
successful root-motion recovery. The source silhouette's horizontal center travels
about 2.38 median silhouette heights, but that is an image-space descriptor and
cannot be treated as calibrated 3D translation.

No dense transfer, skeleton fitting, skin repair, new SkinTokens inference, engine
review or acceptance occurred. First-pose landmark overlays were prepared during
raw rendering; they remain unreviewed registration candidates and were not consumed
by a transfer. Severe upstream failure cannot be repaired by qualifying its export
or forcing the original skeleton to match it.

## Saved evidence and next hypothesis

Main case: `experiments/out/dog_actionmesh_hurdle_endframe/`.

- `workflow-review.json`: rejected status, stage counts, hashes and GPU stop state.
- `source-review.json`, `source-coverage.json`: action-specific observations and coverage.
- `raw-motion-review.json`, `trajectory-audit.json`: shape failure and descriptive travel.
- `diagnostic.mp4` / `.gif`: source versus raw recovered surfaces.
- `source-comparison.mp4` / `.gif`: rejected first source versus endpoint revision.
- `run-record.json`, `gpu-stop.json`, `startup-diagnostic.json`: actual runtime evidence.

The next bounded hypothesis is to separate **whole-character travel from pose
reconstruction**: retain the source and its image-space trajectory, test root-relative
conditioning, then compare body shape and source fidelity before restoring any
estimated global motion. The failure also appears near a temporal window boundary;
that competing explanation remains unresolved. Neither mechanism was isolated by
this trial. Changing conditioning must not discard the trajectory or pretend a 2D
path determines a unique physical 3D jump.

Validation completed: source/reference/rig and inference-input hashes, finite raw
arrays, all raw/source review poses, explicit stop receipt, and complete diagnostic
MP4 decoding. No claims of animation-quality acceptance or generalization follow.

Follow-up: the [translation-only centering trial](dog-actionmesh-hurdle-centering.md)
removes the catastrophic elongation on this same source. Paw fidelity and world
trajectory remain unfinished; this failed baseline and its rejection are preserved.
