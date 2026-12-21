# Integrated MoCapAnything route

**Current exploration scope (2026-09-15): nonhumans.** The user clarified that
MoCapAnything is wanted for animal/nonhuman recovery, not as a human SAM
replacement. The [raccoon walk trial](reviews/raccoon-mocap-walk.md) retains both
joint-based and learned-rotation outputs. It recovers partial action but fails
posture/paw fidelity and learned stride range; neither candidate is promoted.

The user then judged the raccoon worth improving and requested smoother feet.
The [bounded paw cleanup](reviews/raccoon-mocap-feet-smoothing.md) preserves the
recovered gait while reducing temporal jitter. This is a post-recovery candidate,
not a new inference or a contact/skin qualification.

The [fixed-crop ablation](reviews/raccoon-mocap-stable-crop.md) changes only video
image features while preserving the raccoon, saved masks and reference. It fails
the jitter-improvement gates: mixed paw results and only 3.6% mean improvement.
Keep the previous smoothed candidate; fixed cropping is not promoted.

The [human-first walk retest](reviews/human-mocap-walk.md) uses the unchanged V2
model with independent normal human rest anatomy and a reviewed human video.
It recovers a recognizable walk and transfers diagnostically to Salvage, while
foot/head correspondence and contact quality remain unresolved. This experiment
uses case scripts; it does not change the CLI default or replace the endorsed SAM
route. Old character-conditioned failures and failed memory trials remain valid.

`animagic concept --motion mocapanything` now runs the corrected custom-rig
video-to-joint adapter and selectable rotation decoding through the shared
character, export and review workflow. It is an explicit experimental route;
the existing `track` and `rdmesh` defaults are unchanged.

```text
prepare: SkinTokens or an existing rig -> rig qualification
concept: source video -> foreground/crops -> float32 image features
        -> learned joints + retained learned rotations
        -> selected rotation decoder -> skeleton comparison
        -> diagnostic skinned GLB/BVH -> exported-motion and workflow reviews
```

Rigging is a separate, reusable stage. The existing `prepare --use-skeleton`
option supplies a skeleton to SkinTokens; the new motion route consumes the
resulting prepared rig. It does not change SkinTokens weights, compression or
transfer, and it cannot cure rig-quality failures. A deliberate
`--allow-unqualified-rig` run remains diagnostic.

## Runtime configuration

Install the lightweight review dependency with `pip install -e '.[mocap]'` in
the main environment. Use the existing isolated MoCapAnything environment for
model execution; its PyTorch/torchvision/transformers and upstream dependencies
are separate from the main CLI. The pipeline checks required files and records
runtime package versions. It does not install packages or download checkpoints.

Copy [the configuration example](../profiles/mocapanything.example.json) and set
`python`, `upstream` and `models` to the prepared runtime. Paths are resolved
relative to the configuration file. Expected model layout:

```text
models/
  dino/       # DINOv2-large model, config and image processor
  t5/         # T5-base model and tokenizer
  weights/video2pos2rot_epoch60.pt
  bria/       # RMBG-1.4, needed only for foreground=rmbg
```

`device` is `auto`, `cpu`, `mps` or `cuda`. `auto` selects an available local GPU
before CPU. Explicit unavailable devices fail. The tested deployment is local
MPS; CUDA is selectable in an already provisioned local GPU environment, but
this route does not automatically provision or submit MoCapAnything to RunPod.
`--backend runpod` still applies to the separate SkinTokens preparation route.

Image features and motion inference run in float32, including on MPS. Checkpoint
loading is strict. Raw joint and rotation outputs, exact encoder tensors and
the padded model batch are retained. The batch uses parent-local rest offsets,
separate source/reference camera transforms, and one matching reference pose/
rotation memory entry. No expanded pose-memory library or endpoint fit is enabled.

## Source and camera contract

For an existing clip:

```sh
animagic concept CHARACTER 'natural fall' \
  --motion mocapanything --mocap-config /path/to/mocap.json \
  --source-video /path/to/fall.mp4 --view side --playback one-shot
```

Omit `--source-video` to generate one clip using the configured video provider and
the prepared character's appearance render. Multiple chained beats are currently
rejected. Playback intent is recorded and checked; the route does not force a loop
or settled ending.

The configuration's `video_view` can identify a camera in `cameras`. Otherwise
the route uses the prepared character's cameras and the normal view selection.
`reference_view` defaults to `three_quarter`; its rest image and camera-space joint
positions are paired. A custom `reference_image` requires its matching `cameras`
file. Custom images must be transparent RGBA renders of the actual rest rig;
this correspondence is a declared assumption, not something the model certifies.
Camera JSON uses the existing `{"cameras": {"view_name": {"matrix_world": ...}}}`
format. The adapter validates a single ordered root, 2–150 unique joints, nonzero
rest segments, proper coordinate rotations and exact neutral FK conversion.
Rigid armature translation/rotation is supported; nonrigid scale/shear is rejected.

Foreground modes are explicit:

| Mode | Input and limitation |
| --- | --- |
| `rmbg` | Local RMBG model; saves inferred masks. This device-portable adapter needs its own visibility review. |
| `masks` | `masks` points to an NPZ containing uint8 `alpha[T,H,W]`, matching every conditioning-video frame. |
| `black-matted` | Compatibility with the saved experiment: reconstructs silhouette from an already black-composited video. Not a generic background remover. |

An optional `conditioning_video` must accompany `--source-video`. It declares a
synchronized derivative of the same full clip, and duration is checked. Equal
duration does not prove identity or synchronization. Exact selected frame indices,
effective FPS, masks, crop boxes, edge-touch warnings and reference crop are saved.
Sampling starts at zero and preserves clip duration. No first-frame substitution
or camera-specific rectification override is added.

## Decoding and resuming

`decoder` choices:

- `geometric`: the minimum-swing, fixed-length baseline from the saved experiments.
- `learned`: retain the model's own rotations as the selected output.
- `anatomical`: experimental bend-plane roll; requires a name-based `hinges` JSON
  file. This regressed noisy-input mesh error and is not automatically selected.

An anatomical profile contains `{"hinges": [{"upper": "BONE", "joint": "BONE",
"end": "BONE", "axis": [1, 0, 0], "limits_deg": [0, 145]}]}`. These are explicit
anatomical priors in common armature rest axes, not axes inferred from bone tails.
Every route retains the learned BVH for comparison. Missing directions, weak
bend planes, unobserved leaf orientation and length inconsistencies stay visible.
Hands/head/toes, world root travel, floor and contacts remain unresolved.

Stages: `video`, `inputs`, `features`, `predict`, `decode`, optional `recover` /
`recover_review`, `skeletal`, `quality`.
Changing the decoder configuration reuses unchanged inference. To rerun only
decoding and downstream export:

```sh
animagic concept CHARACTER 'natural fall' --motion mocapanything \
  --mocap-config /path/to/mocap.json --source-video /path/to/fall.mp4 \
  --view side --playback one-shot --from-stage decode
```

The character, concept, camera view and playback intent identify a route-specific
directory. Each changed or forced stage writes a new immutable attempt under
`stages/STAGE/HASH-ATTEMPT/`. Completed outputs are reused only after checking
their byte hashes and input/configuration contract. Failed attempts and completed
raw predictions survive export failures. `--force` deliberately reruns all stages;
it is not needed for ordinary decoding/export retries. Model, runtime, source,
rig or relevant adapter changes invalidate dependent stages.

## Review and evidence

Every decode writes a source/learned/inferred/selected/other-view skeleton sheet
and normal/slow videos before diagnostic skin export. The other skeleton view
is a camera-space rotation of the same reconstruction, not a second observation.
Automatic rendering is not semantic approval. The actual exported GLB is
reimported and numerically checked; the shared hash-bound review system withholds
`summary.export` until the required motion, deformation, playback and engine
reviews are current. Unreviewed files remain in `candidate_export`.

Fractional source FPS is preserved in skeletal export, previews and reimport.
An ordered triangle-corner comparison can measure roundtrip error when glTF splits
seam vertices. It requires full surface coverage and does not bypass the separate
rig/weight-correspondence check or approve deformation.

The [Salvage integration test](reviews/salvage-mocapanything-integration.md)
reproduces frozen learned predictions exactly and the simpler geometric motion
to numerical precision. The current fall and binding remain unqualified. This
establishes integration parity, not a first-try animation-quality improvement.

The subsequent [checked-landmark fall trial](reviews/salvage-landmark-fall.md)
reuses those predictions and the SkinTokens rig without another GPU run. Manual
native-frame landmarks and surface contacts improve landing height, but the
candidate remains rejected because body motion between annotated poses and the
ending regress. This is an experimental post-inference diagnostic, not an enabled
pipeline stage or a qualified automatic detector.

The [continuous-curve follow-up](reviews/salvage-curve-fall.md) improves the
between-frame fit and imposed ending using the same saved inference. It remains
experimental: reaching pose, floor penetration, hidden depth and deformation
still fail review, and sampled GLB interpolation differs from the fitted curve
between keys. Neither trial is an automatic cleanup stage or a promoted default.

## Shared surface gates

Pass `--measurement-profile` to include declared full-triangle collision pairs
and checked visible-surface evidence in the mandatory shared quality stage.
The profile persists for `check-motion`; missing evidence withholds numerical
approval. See [measurement gates](measurement-gates.md) for the strict schema,
subframe sampling, coverage accounting and limitations. The
[fresh measured fall](reviews/salvage-measured-fall.md) used new local MPS inference
with the saved source and SkinTokens rig, then failed these gates. No experimental
arm repair, walking prior or new SkinTokens generation ran in that trial.

## Optional root and support recovery

The [root/contact recovery stage](contact-recovery.md) fills the decoder's missing
world-trajectory step using checked source and support evidence. Configure
`contact_recovery` in the runtime JSON to run it after decoding. Numeric recovery
and skeleton review have separate cacheable stages, and all exports still pass
through the shared rejection checks. The [Salvage trial](reviews/salvage-contact-recovery.md)
lands and settles more convincingly, while remaining unqualified for delivery.

An optional [`opening_pose` profile](opening-pose.md) adds `opening` after
`recover` and before `recover_review`. It pins a source-matched static reference
and a phase release; the exported opening is checked again during `check-motion`.
This requires `contact_recovery` currently and does not repeat neural inference.
