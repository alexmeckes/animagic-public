# Hurdle tail and hind-leg regression

User feedback: “the tail and back legs get a bit messed up there.” The tighter-crop
candidate improves front-leg pairing but worsens these local regions. Its animation
remains unqualified. This audit reuses the saved outputs; no GPU inference, new
source, transfer, rig fit or skin edit was performed.

## Observed

Compare the same-time masked source, centered recovery, and tighter-crop recovery
in `experiments/out/dog_actionmesh_hurdle_foreground/rear-audit/rear-sequence.jpg`.
The enlarged sheet covers frames 14, 15, 16, 17, 20 and 30. The existing whole-body
review covers all 31 native poses from both sides, plus selected three-quarter
views. These are ordered-frame inspections, not real-time playback claims.

- The source tail retains a single continuous silhouette; the selected conditioning
  images do not clip it. The crop audit preserves every pixel above alpha 3/255.
- By frame 15 / 2.5 seconds, the tighter-crop recovered tail bends back into an
  unnatural loop. From frame 16 it develops the fork-like appearance that persists
  through the end. Fixed face connectivity means this is deformed/folded surface
  geometry, not a newly generated topological branch.
- The hind feet become thinner and distorted during landing and remain malformed
  in the ending stance. The earlier centered run also has hind-foot errors, but
  they are less severe in the enlarged comparison.
- These errors are already in raw ActionMesh arrays, before original-character
  transfer or SkinTokens fitting. Better front-leg pairing did not fix the full
  motion or preserve all local geometry.

## Local measurements

`experiments/audit_hurdle_rear.py` freezes first-pose surface regions independently
for each mesh: upper/rear tail and two low hind-foot/ankle patches. It tracks
rest-relative edge strain and triangle-area collapse over all 31 poses. The exact
bbox selectors, counts and artifact hashes are saved in `regional-strain.json`;
these are approximate surface regions, not anatomical joint measurements or
common-vertex correspondence between the different anchor meshes.

| Local edge absolute log-strain p95 | Frame 14 | Frame 15 | Frame 16 | Final frame |
| --- | ---: | ---: | ---: | ---: |
| Earlier tail | 0.513 | 0.481 | 0.575 | 0.625 |
| Tighter-crop tail | 0.467 | 0.976 | 1.146 | 1.303 |
| Earlier positive-X hind patch | 0.799 | 0.650 | 0.918 | 1.171 |
| Tighter-crop positive-X hind patch | 0.601 | 0.721 | 0.989 | 1.622 |
| Earlier negative-X hind patch | 0.748 | 0.699 | 0.714 | 0.949 |
| Tighter-crop negative-X hind patch | 0.438 | 0.474 | 0.793 | 1.334 |

The tighter crop also changed the anchor mesh's size/shape and topology. These
within-run relative measurements corroborate the visible regression; they cannot
assign the regression uniquely to crop occupancy, latent motion or the decoder.
The whole-mesh final p95 improved in the preceding trial while all three local
regions worsened. A global statistic must not override these regional failures.

## What the window evidence does and does not establish

The saved installed configuration uses 16-frame temporal context and a stride of
15 for both motion generation and mesh decoding. The decoder uses an already
recovered mesh as the next window's anchor. That makes propagation of bad geometry
a plausible contributor to persistent damage.

However, the tail is already damaged at frame 15, before the first new output of
the second window. Therefore the window handoff cannot be treated as the sole
established cause. Nor can these final arrays separate an incorrect motion latent
from errors introduced by mesh displacement decoding.

The next useful controlled test is to retain the same conditioning and save the
anchor mesh plus motion latents, then compare mesh decoding with the current
stride versus more overlap. Hold latent motion fixed; review tail, both hind
patches, front-leg pairing, elbow folding and source fidelity together. The test is now recorded in the [frozen-motion decoder comparison](dog-actionmesh-hurdle-decoder.md): it improves the middle rear geometry but adds a later transition and leaves the complete animation rejected. If local geometry still fails, an anatomical motion/shape constraint
is needed rather than repeatedly regenerating crops or cosmetically smoothing a
rejected surface. No solver defaults or quality thresholds are promoted here.
