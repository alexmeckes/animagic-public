# Salvage conditioned run

**Visual decision: rejected by the user.** The technical checks below pass, but
the result still reads as a stiff shuffle and is not an accepted running asset.
Do not treat its numeric qualification as animation-quality approval.

The subsequent [skeleton-only recovery test](salvage-skeleton-recovery.md) now
separates source agreement from 3D gait quality. It restores knee action but
still lacks a clear flight phase and leaves the far arm inferred. Continue from
that motion diagnostic before returning to mesh repairs.

Review against source frames 114–141 shows shallow knee action and awkward arm
placement in the reconstruction. The last conditioning pass reduced peak knee
flexion from approximately 38/23 degrees to 31/18 degrees while preserving the
already problematic upper-body motion. The source's apparent facing also changes
across this interval. These observations do not isolate a single cause, but they
rule out treating cuffs, interpolation or a lower strain score as the whole fix.

The next diagnostic should judge recovered whole-body motion on a simple
skeleton before mesh conditioning. It must preserve convincing stride, arm/leg
coordination, body support and source fidelity. Skin repairs should then preserve
that accepted motion. Do not run another cuff/weight/smoothing pass as a substitute
for fixing the gait.

The rejected candidate is `experiments/out/salvage_run_pilot/conditioned_run_final`.
It continues the reconstructed Salvage run with the repaired cuff geometry.
This is a case-specific automated conditioning experiment, not a manually keyed
replacement or a new universal solver default.

The delivery is `godot_preview/project.godot`, with `character.glb`, `run.json`
and `salvage_hermite_player.gd`. Space pauses; keys 1–3 change the camera.
The actual Godot recording is `review/godot_run.mp4`.

## Repairs

Bounded periodic corrections adjust hips, knees, ankles and root while preserving
the reconstructed upper-body local rotations. The objective checks lower-body
edge strain, planted-foot speed, sole orientation, contact height, swing clearance
and acceleration. Smooth knee bounds replace a hard extension clamp that caused
between-key velocity discontinuities. One constant 0.001378-unit lift grounds
the cycle; there is no per-frame floor clamp.

Ordinary exported interpolation still produces acceleration spikes. GLB
CUBICSPLINE and Godot native cubic trials were insufficient in the tested
importers/player. The delivered player evaluates periodic component-Hermite
curves in Godot's imported local bone space and normalizes quaternions. Imported
keys are retained. The GLB alone is not the qualified playback deliverable.

A close-up exposed a separate material issue. Camera rays hit intact trouser
faces 3738/3739 at the bright collar patch, not background. A feathered vertex
color corrects the pale hidden garment band below rest height 0.13. The inner
cuff material is dark and unlit. Existing geometry, skin and motion binary
bytes are preserved; material metadata and added vertex colors change. Boot
components are excluded from the tint. The source Salvage asset is untouched.

## Evidence and scope

Godot 4.7 checks at 144 and 288 samples/second pass the explicit delivery contract.
The 288 Hz results are:

| Check | Result | Limit |
| --- | ---: | ---: |
| Original left/right leg-region peak strain | 23.20% / 23.13% | 25% |
| Peak acceleration, % rest diagonal/s² | 1451.49 | 2000 |
| Ground penetration | 0 | 0.05% diagonal |
| Frozen planted-phase slip, left/right | 2.63% / 3.57% diagonal/s | 5% |
| Frozen planted-phase sole spread | 0.87% / 0.98% diagonal | 1% |
| Frozen planted-phase maximum sole height | 0.45% / 0.41% diagonal | 0.5% |
| Godot saved-pose error versus Blender export | 0.00285% diagonal | 0.01% |

Prior leg strain was approximately 34.9%. Loop seam and inferred surface
continuity checks pass. Imported rest positions and triangle sets must match
the inspected rig before motion is evaluated.

Contact uses the previously inferred actor speed, 0.74398749 units/s along Godot
+Z. The automatic contact detector passes over three travelling cycles. Its
erosion leaves only a short interior interval for the left foot, so the report
also checks longer frozen stance phases: height, slip, spread and duration.
Neither stance timing nor speed is ground truth. The shorter automatic interval
must not be presented as evidence for the whole stance.

Raw stationary-world reports still flag in-place foot sliding; raw GLB subframe
reports still flag interpolation. Both remain saved. Scoped qualification
combines actor-relative playback/deformation with world-space contact without
relaxing numeric limits.

Visual review covers front, side, opposite side, cuff close-ups and material
diagnostics at matching imported frame rates. Arbitrary self-intersection and
future poses remain unverified. Original upper-arm region peaks remain about
33%/45%; this lower-body pass did not target them. The reconstructed gait's
asymmetry/style is retained. Shared solver promotion requires held-out rigs
and animations.

## Reproduce

Run from the Animagic repository root. The final solve starts from saved refined
controls; earlier trial folders remain for comparison.

```sh
.venv/bin/python -m experiments.condition_salvage_run --out experiments/out/salvage_run_pilot/conditioned_run_final --initial experiments/out/salvage_run_pilot/conditioned_run_refined/controls.npz --steps 320
.venv/bin/python -m experiments.export_salvage_conditioned --out experiments/out/salvage_run_pilot/conditioned_run_final
.venv/bin/python -m experiments.qualify_salvage_conditioned experiments/out/salvage_run_pilot/conditioned_run_final --render
```

The last command independently requalifies an existing export. It extracts native
tracks, builds periodic slopes, evaluates imported skin motion at both rates,
verifies saved-pose fidelity, packages the viewer and records hashes in
`delivery_manifest.json`. No generation, tracking or remote GPU request is involved.
