# Fresh turning-hop test

2026-09-17. **Rejected at raw recovery, before original-mesh transfer or rig fitting.**
The same original low-poly beagle received a fresh five-second AI video: crouch,
sideways hop with a turn, landing and a held finish. One video generation and one
ActionMesh inference ran. The dedicated GPU was stopped after retrieval (EXITED;
548 seconds for the session). No new SkinTokens prediction ran.

## Source and conditioning

The generated turn was substantially larger than the requested 45 degrees. All
121 source frames were reviewed; the coherent result was retained as a harder
diagnostic, with that deviation explicit. Far limbs occlude during the turn.
One TypeSafe advisory call agreed that the written observations support flight
and a held ending but contradict the requested angle; it did not approve the
video or dispatch the GPU.

BRIA masks were inspected at all 31 recovery frames (6 fps). Integer translations
centered silhouettes without per-frame scaling; the inverse mapping preserves
visible input pixels. Both image-space translation axes were removed. The saved
silhouette center is a pose-dependent proxy, not calibrated root travel or floor
contact. ActionMesh ran once, seed 44, decoder stride 8, with saved motion latents
and upstream/configuration snapshots. Raw output is immutable.

## Result

All 31 raw poses were inspected from opposing sides. Opening and crouch remain
recognizable, but around 2.83–3.00 seconds stretched, crossing surface strips appear
through the torso and limbs. They persist and worsen in the standing finish.
The source remains visibly coherent at those times.

| Time | 95th-percentile edge length / opening length | Edges stretched over 2x |
| --- | ---: | ---: |
| 2.50 s | 1.33 | 0.88% |
| 2.83 s | 4.48 | 13.22% |
| 3.00 s | 4.41 | 14.78% |
| 3.33 s | 4.71 | 16.05% |
| 5.00 s | 6.01 | 19.56% |

These are descriptive unique topology-edge measurements against frame zero,
excluding opening edges shorter than 1e-6. They are neither semantic limb scores
nor universal pass thresholds. Near-unity median edge ratios conceal extensive
local damage, so the full sequence and tail distribution matter.

The observed failing layer is recovery. Large heading change and newly visible
surfaces are plausible correspondence challenges, but this run does not isolate
their contribution from conditioning, latent prediction or decoding. No smoothing,
shape fit, transfer, skeletal fit, export validation or engine playback was run
after this failure. The prepared early-rig scripts were not executed; cached rigid
skin controls do not qualify this action. No user acceptance is inferred.

## Artifacts and next diagnostic

Case directory: `experiments/out/dog_actionmesh_turn_hop/`.

- `ai-video-vs-raw-recovery.mp4` and `.gif`: labeled two-column comparison.
  Source is 24 fps; native 6 fps recovery poses are held between samples, with no
  invented interpolation. A fixed-size source crop follows saved silhouette
  centers. GIF repetition does not imply a seamless loop.
- `raw-motion-review.json`: hashes, all native-frame edge metrics, reviewed views,
  explicit rejection and skipped stages.
- `workflow-review.json`, `source-review.json`, `conditioning-review.json`:
  stage decisions and limitations.
- `overlap/output/`, `checkpoint/`, `run-record.json`, `manifest.json`:
  saved recovery and provenance for a bounded diagnostic without regeneration.
- `dog-actionmesh.glb`: rejected raw morph surface, **not a rigged game asset**.

The next useful diagnostic is a known rotating, articulated mesh rendered from a
fixed camera, passed through the same conditioning/recovery, with a no-turn
control. Separate rigid heading from articulated surface error in evaluation.
Only then choose a rotation-handling or correspondence change. Repeating this
source with an unchanged seed policy or fitting the original skeleton to the
broken surface would not isolate the problem. No shared solver defaults changed.

Subsequent [known-motion controls](dog-actionmesh-rotation-control.md) did not
reproduce the tearing but exposed missing heading. An image tracker then passed
the controlled turn and [failed on this AI clip](dog-ai-hop-heading.md), confusing
articulated pose with orientation. Neither experiment repairs or explains this
raw surface failure; its rejection remains unchanged.

The subsequent [bounded local shape repair](dog-turn-hop-shape.md) also fails
visual review despite lower stretching. It does not alter this raw rejection.
