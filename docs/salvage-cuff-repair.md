# Salvage cuff repair: deformation and clothing attachment

The later [conditioned run](salvage-conditioned-run.md) is now the retained
Godot review delivery. It addresses the motion/contact/interpolation failures
below and corrects the pale garment patch at the collar. This document records
the preceding fixed-motion geometry repair and its limitations.

The selected visual-review candidate is
`experiments/out/salvage_run_pilot/binding_repair/cuff_lined/animated.glb`.
The cuff openings visible in the close-up bend checks are closed in the inspected
candidate. This does **not** qualify the whole animation suite: deformation,
contact and dense acceleration checks still require work.

## What changed

The boots and trousers are separate surface components. The trouser hems have
two open 15-edge rings at rest z≈0.078613. Their independent weights let the hem
and boot top separate or intersect during bending. Edge strain and coincident
seam checks alone did not detect this attachment failure.

The repair keeps the lower boots (z≤0.075) rigid and couples 208 nearby pairs of
vertices across the upper boot/trouser interface. Eight calibration poses and
28 saved run samples constrain one static weight table. The same run BVH is
exported byte for byte; no manually authored motion replaces the reconstruction.

A short inner cuff is extruded from each actual open trouser hem: 30 quads,
60 triangles in total. Each cuff tapers to 80% radius and extends 0.025 model units
inside its boot, inheriting hem weights. A dark inner material closes the small
remaining opening in deep flexion. These are connected extensions of the
clothing surface, not detached patches. Original outer vertex positions and
motion remain unchanged within export precision. The final GLB has 9,922
triangles, versus 9,862 previously.

Blender's GLB export removed some tiny original skin weights. The export helper
restores these on explicitly matched original vertices, including new material
duplicates at the hem, and then verifies the actual animated export. Original
surface motion differs by at most 0.000105% of the model diagonal from the coupled
skin before lining. Protected lower-boot motion differs by about 0.000001 model
units after the additional export round trip. Source asset and game files remain
untouched. `rigged.blend` is the editable neutral checkpoint.
`review/inner_cuff_topology.png` isolates the actual added strips with visible
edges. The executed Blender scene validator reports `pass_with_warnings`:
no degenerate faces or non-manifold edges, with open-edge/duplicate-coordinate
warnings from the split render mesh and intentional clothing openings. Those
warnings are recorded in `scene_validation.json`; they are not a watertightness
or all-pose deformation approval.

## Validation and tradeoffs

The fixed-camera close-up compares the previous full-hip repair with the final
lined cuffs. Neutral, bilateral deep flexion, left/right spread strides and
bilateral knee bends were inspected. The final close-ups close the previously
visible white openings. The same camera and unchanged motion are used for the
before/after run video. These pose configurations have been reused during
development and are not an untouched generalization test set.

The best **strain-only** trial (`cuff_transition/`) reduced geometric boot-region
peaks from 28.50%/36.92% to 13.14%/11.17%, and passed the frozen original foot
deformation regions at 19.21%/19.28%. However, close-up review still exposed
openings and boot penetration. It is not the selected visual repair.

Coupling the shells closes most of the opening but trades away some of that
strain reduction. The selected lined candidate's original leg-region peaks are
34.87%/34.89%, versus 39.56%/39.17% before this work. Worst-frame p95 worsens from
22.38%/23.58% to 24.43%/24.59%. Frozen foot-region peaks are about 34.9%, still over
the 25% gate. Keep these failures visible; a closed cuff does not prove good
deformation everywhere. Self-intersection and volume preservation have not been
exhaustively measured across arbitrary animations.

The stationary-ground contact check remains failed. This is an in-place run;
using the saved inferred belt speed of 0.74398749 model units/s, maximum horizontal
residual slip in the saved stance cores is 1.26%/1.15% diagonal/s. That is an
additional diagnostic, not a replacement approval: phase, speed and contact are
inferred, and stance sole-height spread is still 1.94%/1.70% diagonal.

## Rejected experiments

- Making the whole junction rigid to z=0.12 (`cuff_attached/`) pushed original
  leg-region strain above 72%. Pinning a narrow hem band without refitting
  (`cuff_hem_anchor/`) exceeded 170%. Neither was exported for delivery.
- The cubic-interpolation trial at `cuff_transition/smooth_playback/` is not
  selected. It preserves key poses but fails playback/acceleration checks after
  Blender import. The installed Blender 5.1.1 importer discards input cubic
  tangents and creates automatic Bezier handles (`animation_node.py:67` and
  `animation_utils.py:78`). Therefore this import is not a faithful evaluation of
  the supplied tangents.
- A separate Godot 4.7 runtime check using the actual GLB also fails dense
  acceleration: 2,111% diagonal/s² at 144 Hz with import baking at 288 Hz, and
  4,287% at 288 Hz with baking at 576 Hz. Default 30 Hz import baking yielded
  4,602% at 144 Hz. Original linear playback measures 2,322% at 144 Hz. No
  interpolation variant or relaxed quality policy was promoted.

The cubic experiment uses the documented
[glTF cubic sampler layout](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#interpolation-cubic).
The target-engine probe uses
[Godot GLTFDocument](https://docs.godotengine.org/en/stable/classes/class_gltfdocument.html)
to import an isolated scene, samples AnimationPlayer/skeleton transforms, and
evaluates the imported skin on the CPU. It does not edit the Salvage project or
claim GPU rendering validation.

## Reproduction

From the animagic repository, using existing saved inputs:

```sh
.venv/bin/python -m experiments.refine_salvage_bindings --seed experiments/out/salvage_run_pilot/binding_repair/full_hip_multipose/fitted.npz --out experiments/out/salvage_run_pilot/binding_repair/cuff_transition --release-cuffs
.venv/bin/python -m experiments.refine_salvage_bindings --seed experiments/out/salvage_run_pilot/binding_repair/cuff_transition/fitted.npz --out experiments/out/salvage_run_pilot/binding_repair/cuff_coupled --release-cuffs --couple-cuffs
.venv/bin/python -m experiments.export_salvage_binding_repair --out experiments/out/salvage_run_pilot/binding_repair/cuff_coupled --source experiments/out/salvage_run_pilot/binding_repair/full_hip_multipose
/Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup --python experiments/blender_salvage_cuff_lining.py -- --input experiments/out/salvage_run_pilot/binding_repair/cuff_coupled/rigged.glb --out experiments/out/salvage_run_pilot/binding_repair/cuff_lined
.venv/bin/python -m experiments.export_salvage_cuff_lining
.venv/bin/python -m experiments.review_salvage_cuffs --out experiments/out/salvage_run_pilot/binding_repair/cuff_lined
```

The reusable workflow lesson is to test clothing attachment and overlap in
close-up, in addition to strain. Discover actual surface components and open
boundaries, preserve a fixed motion and comparison regions, and distinguish
skin changes from topology changes. The coordinate bands in this experiment
remain a Salvage-specific profile, not universal anatomical defaults.
