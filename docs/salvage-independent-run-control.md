# Independent run control on the Salvage deckhand

2026-09-10. The user requested an independent run on the same mesh and skin to
separate reconstruction failures from binding failures. The comparison is
complete; both outputs remain diagnostic candidates.

## Control and fixed variables

The local deckhand animation is a walk with existing qualification warnings.
The earlier authored run changes the lower-body rig/mesh. Neither is a clean
same-skin independent running control.

Instead, this experiment uses `Run` from the official
[Three.js Soldier asset](https://github.com/mrdoob/three.js/blob/dev/examples/models/gltf/Soldier.glb).
The official [animation blending example](https://github.com/mrdoob/three.js/blob/dev/examples/webgl_animation_skinning_blending.html)
identifies Mixamo as the model source and selects this clip as its run. This is
an independent authored animation reference, not a generated-video solve or a
claim that repository licensing establishes separate asset rights.

Evidence root: `experiments/out/salvage_run_control/`. Source bytes, extracted
poses and retargeted output hashes are in `control.json`; source renders are
under `reference/`.

The control and rejected reconstruction use byte-identical `rigged.glb` and
`rig_data.npz`, preserving mesh, materials, weights and rest skeleton. Front,
side and opposite camera JSONs match exactly. Both cover 84 frames at 24 FPS,
each at its native timing. Side-by-side frames are not phase-aligned truth.

## Retargeting and verification

The reference stride period is 0.7 seconds. Horizontal body axes are aligned to
the deckhand. Limb directions transfer using rest-axis corrections and fixed
target bone lengths. Hip displacement is scaled by mean leg-length ratio and
horizontal movement is centered. Source foot global delta rotations are retained.
One constant vertical offset (0.0518 model units) registers the control's rigid
boot envelope to the floor. No per-frame clamping, motion optimization or skin repair.

- Source action resampling reproduces its original mesh within 0.00000127 world units.
- Transferred thigh, calf, upper-arm and forearm directions match the source
  within 0.0001 degrees across the sampled frames.
- All 45 deckhand bones map into the export.
- Control export/reimport vertex error is 0.0000586% of rest diagonal, below 0.01%.
- Three identical-camera render pairs and normal/slow comparison videos are saved.

This establishes segment direction transfer and serialization. It does not
establish appropriate foot placement, belly clearance, dynamic balance or
anatomical suitability for this character. The human reference has different
proportions; this is not ground-truth deckhand motion for a recovery benchmark.

## Results

| Measure | Reconstruction | Independent run on same skin |
| --- | ---: | ---: |
| Stride period | about 1.13 s | 0.70 s |
| Knee flexion | about 78°/75° in selected central cycle | 135°/126° over sampled control |
| Maximum leg-region edge strain, L/R | 77.4% / 98.2% | 113.9% / 177.1% |
| Floor penetration, percent of rest diagonal | 2.15% | 1.03% |

The deeper, faster control has a different recovery pattern visible in the
comparison. It still deforms boots/cuffs; stronger motion increases some
failures. Strain percentages describe local edges, not whole-leg stretching.

Maximum control strain occurs near rest position (-0.043, 0.042, 0.109). One
edge endpoint mixes about 6% thigh, 37% calf, 56% foot and 2% waist; its neighbor
mixes 44% calf and 55% foot (rounded values). This attachment crosses moving
segments and is evidence that binding contributes to damage. It does not prove
that all failures have this one cause.

Source/comparison contact sheets and selected worst-frame stills were inspected.
Both reconstruction and rig/skin compatibility remain open. The experiment
supports investigating binding independently of video fitting, while retaining
retargeting and joint-placement uncertainty.

Stationary-world slip checks are not qualified for these in-place clips. Floor
registration differs as documented, so penetration is a diagnostic rather than
a controlled improvement claim. No new deckhand loop, engine playback or
subframe qualification is claimed.

## Artifacts and next step

- `review/comparison.mp4`: reconstruction left, independent run right; front
  above and side below, at normal speed.
- `review/comparison_half_speed.mp4`: same comparison slowed down.
- `reference/source_run.mp4`: independent run on the source character.
- `review/worst_front_009.png`, `review/worst_opposite_017.png`: deformation poses.
- `control.json`, `quality/report.json`, `comparison_report.json`: provenance and checks.

Next bounded hypothesis: isolate leg/cuff attachments with both motions frozen
and separate challenge poses. Check joint placement before treating weight
smoothing as a universal fix. Do not suppress the run to pass strain checks.

## Reproduce

The source asset must already exist at its saved path; verify its hash against
`control.json`. These commands do not repeat the download.

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python experiments/blender_extract_run_control.py
.venv/bin/python -m experiments.retarget_salvage_run_control
```
