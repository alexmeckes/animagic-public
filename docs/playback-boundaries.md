# Explicit loops and settled one-shot endings

The fox diagnostic's 21-frame excerpt was not a complete gait cycle. Repeating it
introduced a jump even after its poses were reconstructed accurately. We selected
frames 1 through 17 (zero-based, end-exclusive index 18): a 17-frame cycle at 12 fps,
or 1.4167 seconds. The original speed, interior poses, rig, skinning and material
are preserved. No crossfade, foot blending or speed adjustment was applied.

The boundary pose, foot phase and central-difference foot velocity match exactly
at selected endpoints 1 and 18. Whole-mesh boundary step drops from 8.290% to 2.710%
of mesh diagonal, and boundary acceleration drops from 12.101 to 3.193% of diagonal
per frame squared (74% lower). The latter is below the cycle's interior 95th-percentile
acceleration of 6.055%. These are discrete playback continuity measures, not a claim
that the authored gait has physically perfect contact.

## Review and deliverables

- `experiments/out/loop_boundary/comparison.mp4`: original excerpt on the left,
  selected cycle on the right, viewed from source and opposite cameras. The 29.75-second
  comparison spans integer repeats of both sequences (357 frames), so its own end
  does not introduce a new mismatch between the two periods. The columns drift in
  phase because their repeat lengths differ; that is the point of the comparison.
- `experiments/out/loop_boundary/v180/animated.glb`: closed walking cycle, identical
  mesh and animation to the source-camera export. Set the consuming player to repeat.
- `experiments/out/loop_boundary/v180/preview.mp4`: exactly 17 frames, no duplicate
  final video frame.
- `experiments/out/loop_boundary/walk_loop_closed.bvh`: 18 samples including the
  closing pose. Consumers must treat sample 18 as the closure key, not an extra held
  playback frame. The GLB already has the correct duration and key times.
- [playback-boundary-results.json](playback-boundary-results.json): selection,
  seam, export, reimport, and endpoint evidence.

This remains the exact-track fox diagnostic, not a newly generated raccoon or a
validation of imperfect generated-video tracking. The selected segment was found
from reconstructed motion without consulting native ground-truth poses.

## Export timing

The opt-in `export_skeletal(..., loop=True)` path requires a matching final closure
pose. It places the first key at time zero and the closure key at 17/12 seconds.
It retains the closure in GLB interpolation and omits it from the MP4. This avoids
both an initial key delay and an extra repeated video frame. Existing non-loop export
behavior is unchanged.

Both camera exports were baked against all 18 requested poses. The GLB was reimported
at Blender frames 0, 2, …, 34 (24 fps), matching 12 fps keys. Actual GLB sampler bounds
are 0 and 1.4166667 seconds. Reimported endpoint difference is zero; maximum bake
round-trip difference is 0.0000413% of mesh diagonal. All 24 bones and the one material
remain. A non-closing BVH is rejected by the loop exporter. The MP4 was independently
probed: 17 frames, 12 fps, 1.416667 seconds. A comparison frame was visually inspected.

## Generation contract

New explicit concept options:

```sh
animagic concept fox 'The fox walks steadily in place' --playback loop --clip-seconds 8
animagic concept fox 'The fox walks, stops, and looks around' --playback one-shot --clip-seconds 8
```

These are examples for future generation; no new cloud generation was run here.
Loop prompts request at least three consistent middle cycles after a brief lead-in,
without stopping, turning or changing gait. One-shot prompts request completion,
natural deceleration and a settled final second. For multiple one-shot beats, only
the last beat receives the ending instruction. Multiple beats are rejected for a
loop because a sequence of actions is not automatically a repeatable cycle.

Playback intent is included in the concept folder/cache identity and metadata.
Omitting the option preserves existing requests. A generation request is explicitly
marked `validated: false`: wording alone cannot guarantee a seamless loop or stop.
This change does not automatically trim newly generated production exports. Use
boundary validation and a reviewed extraction; the fox experiment demonstrates the
complete selection/export workflow on existing motion.

## Boundary validation

```sh
animagic check-playback path/to/bake.npz path/to/rig_data.npz --mode loop --report loop-check.json
animagic check-playback path/to/bake.npz path/to/rig_data.npz --mode one-shot --report stop-check.json
```

A failed check exits with status 1. The cache must preserve rig vertex order and
faces. The loop check is for in-place locomotion, not arbitrary root-travel loops.
It searches periods of 0.65–2.5 seconds with neighboring frames for velocity estimates,
and checks pose, foot position, heuristic foot phase, foot velocity, moving-foot
excursion, and boundary step/acceleration relative to the interior motion. It rejects
stationary or nonmatching clips instead of manufacturing a transition. Thresholds
are explicit experiment defaults, not calibrated universal perceptual guarantees.
The current foot-phase heuristic assumes Z-up and forward -Y.

The one-shot check requires the final full second to have vertex speeds below 1%
of mesh diagonal per second. A small moving paw cannot disappear into a torso average.
It does not create a stop or certify the beginning of an action. The walking diagnostic
correctly fails this stop check. The check is conservative and needs calibration on
noisy footage and intentionally moving idle poses before automatic production gating.

## Reproduction and validation

Use `/path/to/animagic`, which contains the recovered assets:

```sh
.venv/bin/python experiments/exp_loop_boundary.py
.venv/bin/python -m pytest -q
```

The 34-test suite passed, including cycle selection, stationary/travel rejection,
settled-hold duration and small-limb checks, generation intent validation, and final-beat
handling. Both CLI modes were exercised on the existing fox bake: loop passes,
one-shot fails as expected. Blender rendering and localhost server tests required
execution outside the desktop sandbox; they then passed. No cloud GPU was started.
The previous reconstruction-penalty finding remains the next solver-quality priority.
