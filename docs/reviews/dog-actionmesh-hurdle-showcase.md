# AI video to animated 3D asset: presentation

The user requested a clear demonstration of the AI source followed by the usable
3D result. The showcase distinguishes generated video from the actual exported
mesh without claiming that this morph animation already has a bone rig or has
passed a game-engine integration test.

`experiments/out/dog_actionmesh_hurdle_showcase/` contains:

- `ai-video-to-3d-reveal.mp4`:10.08seconds,1920×1080,24fps. Full AI-generated source
  followed by the animated original mesh and a synchronized orbiting wireframe.
- `ai-video-vs-3d.mp4`:5.04seconds, same resolution and timing, synchronized source
  and textured result side by side.
- Matching GIF versions, render/presentation audits and executed script snapshots.

The source is the original full-frame AI video, including its hurdle and travel.
The output is rendered from the actual repaired GLB, reimported into Blender.
Its existing morph weights are evaluated at24fps using linear interpolation;
there is no new motion recovery or smoothing. The wireframe is the model's actual
triangle-edge geometry on the same animation, viewed through a360-degree orbit.
No hypothetical skeleton or mock engine display is shown.

Labels identify the2D AI video, textured3D mesh,40,000triangles, original UV texture,
and exported GLB. The output caption explicitly states morph targets, no bone
skeleton and untested game-engine integration. The prior GLB reimport check is
valid evidence of an exported asset, not game-engine compatibility or readiness.
The recovered motion still lacks the source's restored physical world trajectory.

Both MP4 files decode without errors. The render was inspected at the leap in
textured and topology views, and the composed source, result and comparison layouts
were inspected for readable labels and framing. The animation itself is unchanged
from the repaired asset's existing review. This is presentation work, not additional
motion, skinning, contact, loop, game-engine or generalization qualification.

Reproduce with `render_hurdle_asset_showcase.py`, then
`package_hurdle_asset_showcase.py`. No GPU service, inference, TypeSafe or SkinTokens
calls were made. No source or delivered animation assets were modified.

## Revised two-column comparison

The user rejected the sequential presentation as unclear. The replacement is
`experiments/out/dog_actionmesh_hurdle_columns/ai-video-and-3d-mesh.mp4` (and GIF):
a synchronized two-column comparison throughout, with a tracked RGB video crop
on the left and a fixed-camera textured/wireframe split of the actual animated
mesh on the right. Captioning is reduced to the source, output and morph/GLB
representation. No bone skeleton is drawn or claimed. Source crop centers use
the saved trajectory; no motion or asset change occurred.
