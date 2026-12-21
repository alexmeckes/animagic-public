# Spider: planted game walk loop

The selected candidate is `experiments/out/spider_walk_v2/game-walk/smooth/`.
It contains a 1.833333-second in-place skeletal walk, the original character mesh
and materials, and its existing calibrated 43-bone SkinTokens rig. No GPU inference,
new rigging or skin-weight edits ran for this finishing step.

## What changed

The prior assisted result is frozen at
`experiments/out/spider_walk_v2/video-guided/agent-finish/refined/`.
Source interval 16–27 at 6 fps supplied a near-repeating stride. One bounded
contact fit authored level sole targets, stance timings, a common stride,
swing lift and an in-place cycle. Three actual low sole vertices per foot
constrained contact. Minimum authored support count is four; physical support
polygon stability was not measured. The torso pose is fixed to the interval mean.

These are deliberate gameplay motion edits, not observed video contacts or a
validation of automatic tracking. Broad stepping motion comes from the assisted
source fit; individual foot paths and stride are changed to obtain planting.

The first 30 fps export passed contact checks but failed the seam velocity bound
(0.12448 versus 0.1 asset spans/second). It remains preserved in `game-walk/`.
One targeted follow-up used periodic cubic interpolation sampled at 60 fps,
retaining every original 30 fps pose exactly. Actual exported curves are linear
between those 60 fps keys. The measured seam velocity difference fell to 0.06491;
it is below the trial bound, not mathematically zero. No further fit was run.

## Actual delivery checks

The Blender GLB reimport and Godot 4.7 imported skin were compared at 221 times,
120 fps, including between-key times. Maximum vertex error was 0.000000505 in
Blender and 0.00002742 in Godot. The GLB has one skin, 43 bones, one animation
and no morph animation.

At matched travel speed 0.234417 units/second (asset width approximately 1 unit),
three repeated cycles pass the scoped contact and seam checks:

| Measure | Result |
| --- | ---: |
| Stance slip speed, p95 | 0.002941 spans/s |
| Maximum stance foot displacement | 0.000400 spans |
| Maximum stance sole height | 0.003841 spans |
| Minimum whole-surface height | -0.001817 spans |
| Loop position mismatch, maximum | 0.0000000843 spans |
| Loop velocity difference, maximum | 0.06491 spans/s |

Small surface penetration remains. The selected sole-triangle metrics do not
establish contact over every visible foot surface. The reference-cycle comparison
uses the same authored stance labels and is not independent source contact truth.

## Visual coverage and delivery

Reviewed all 45 Blender frames at 24 fps from opposing views, an ordered Godot
cycle sheet, both cycle-boundary sheets, and a frame showing the actual exported
skeleton over the mesh. No gross tear appears in those reviewed poses. The
three-cycle movie and GIF use rendered playback of the actual GLB in Godot.
Continuous normal-speed playback was not independently watched by the agent;
aesthetic/action acceptance and user acceptance remain unset. This is a useful
scoped test candidate, not an unconditionally qualified production asset.

- `spider-game-walk.gif` / `.mp4`: actual Godot walk over a floor grid.
- `spider-loop-source-and-rig.mp4`: selected AI-video stride beside the exported
  mesh with its actual projected skeleton, at matched phase.
- `spider-walk.glb` / `.blend`: reusable skeletal asset and editable file.
- `godot-preview/project.godot`: interactive playback with matched travel speed.
- `spider-walk-game-test.zip`: assets, standalone Godot project and evidence.

Scale character movement with model scale and animation playback speed. The
animation is in place; the preview supplies +Z travel externally. Terrain,
turning, transition blending and physical stability have not been tested.

The finishing lesson is to test sole motion with matched world travel and
evaluate both pose and velocity at the loop boundary. Matching endpoint poses
alone missed a seam defect. This one successful case does not promote solver
defaults; next test repeatability on a fresh animal after reviewing this result.
