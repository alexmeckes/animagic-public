# Authored Salvage run

A new run was authored from explicit poses and analytical two-bone IK. No
recovered video rotations or tracked trajectories drive this action. The
original Salvage source file remains unchanged.

## Deliverables

Retained folder: `experiments/out/salvage_authored_run/rebuilt/`.

- `Salvage_Authored_Run.blend`: editable `Run_Authored` FK action with cycle
  modifiers and contact/compression/push/flight timeline markers.
- `Salvage_Authored_Run.glb`: standalone textured skeletal animation.
- `neutral.blend`, `rigged.glb`, `rig_data.npz`: matching revised character rig.
- `run.bvh`, `solve.npz`, `pose_controls.json`: motion and explicit pose controls.
- `review/comparison.mp4`: prior repaired reconstruction above left, new run
  above right, and both new side views below. Each action retains its own cadence.
- `review/named_poses.png`: standing, crouch and raised-knee pose checks.
- `review/leg_topology.png`: authored trouser rings in a posed checkpoint.
- `quality/report.json`, `control_validation.json`, `manifest.json`: evidence
  and remaining limitations.

The Blender file contains baked, editable bone curves, not a live IK control
rig. The authoring script supplies analytical IK and explicit foot trajectories.
The source character, body/face design and boots were retained; the lower
trouser region was rebuilt on the copy, so the lower-body silhouette and fabric
appearance differ slightly. Use this matching rig/mesh with the new action.

## Authoring decisions

The cycle is 0.8 seconds: 48 playback frames at 60 fps, with a matching key at
frame 48. Playback uses frames 0–47; the closure key is not an extra hold.
Left/right contacts are half a cycle apart. Each stance occupies 32% of the
cycle, leaving short flight intervals. The knees bend toward Blender -Y,
the boots stay on their own side, and the chest/arms oppose the legs.

The original ankle pivots were near the soles. The copy places knees at
z=0.205 and ankles at z=0.095, then uses a restrained stride and heel lift for
the short-legged character. Root height is explicitly authored and all sampled
foot targets are checked against the actual two-segment reach.

Weight repair on the old trouser surface still produced poor raised-knee poses.
The lower trouser region was rebuilt with ten tapered twelve-vertex rings per
leg. The body is capped at z=0.235; source boots are retained below z=0.105.
Trouser cuffs follow the shin and overlap the independently rigid boots.
These are intentionally separate capped garment components, not a welded
single-surface character. The new fabric uses a matching solid material; the
body and boots retain their source texture. Surface continuity checks do not
certify the intentional overlap against every possible action.

## Validation and limits

The actual GLB passes finite motion, ground penetration, sampled acceleration,
mesh correspondence, surface continuity, export roundtrip, animation presence,
zero-time origin and the loop seam check. A 241-phase control check verifies
reachable legs, IK/FK target agreement, rotation orthogonality and closure.
Three named poses and the run were rendered from the actual exports and reviewed.
The existing test suite passes: 88 tests.

The generic inferred paw-region strain checks still fail, and stationary-world
slip checks fail for the expected forward travel of this in-place action. In
the authored flat stance interval, the separately measured boots have essentially
zero travel-compensated slip and about 0.11% of mesh-diagonal sole spread.
The nominal belt speed is 0.586 model units/second; it must be matched to the
controller and character scale during integration.

The rig remains `needs_review`: knee folds and broader limb-strain limits are
not fully qualified. Do not reuse these checks as approval for every future
animation, and do not copy the original walk onto the altered rest skeleton
without retargeting and validation. No game integration or suite-wide approval
was performed.

## Reproduction

The scripts are local Blender/Python authoring tools:

1. `author_salvage_run.py` and `blender_salvage_author_rig.py`: authored poses and
   corrected pivots, using the source rig on a separate copy.
2. `optimize_salvage_skin.py` with the authored poses: one static surface weight
   table, not a video-motion fit. Its output supplies the retained upper body.
3. `blender_rebuild_salvage_legs.py`: rebuilt lower garment geometry and boots.
4. `finish_salvage_authored.py`: pose checks and actual skeletal export.
5. `render_salvage_authored.py`, `blender_package_salvage_authored.py`: visual
   evidence and editable Blender action.

`preserve_salvage_mesh.py` retains the neutral mesh payload when Blender would
otherwise split seam vertices during animation export. It validates skin joint
order/materials and maps mesh nodes by name; actual reimport/roundtrip checks
then verify correspondence. It is an experiment utility, not a general exporter.
