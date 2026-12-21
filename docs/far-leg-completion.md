# Completing the raccoon's hidden legs

The saved tracker has very little evidence for the far legs. During the first five
seconds, mean visibility is 78.1% for near hind-leg points and 1.7% for far hind-leg
points; front legs are 49.2% and 9.9%. These are tracker visibility averages over
points assigned by dominant skin weight, not independently measured accuracy.
The current solver has no bilateral gait completion. A low image-space error can
therefore coexist with poor motion on the hidden side.

## Local candidate

`experiments/exp_far_legs.py` reuses the complete fresh-raccoon pipeline output.
It requires no new generation, tracking, or cloud compute. The original output is
preserved; production solver defaults are unchanged.

1. Fit the visible foot motion during 0.5–4.5 seconds to a periodic signal. Its
   inferred stride is 29.17 frames, or 1.215 seconds at 24 fps.
2. Fit visible-leg local rotations with two harmonics, mirror across the body's
   sagittal plane, and offset each paired far leg by half a cycle. This explicitly
   assumes an alternating walk. Chain identities and the walking interval are
   selected for this clip, not discovered automatically.
3. Optimize only the ten far-leg bones for floor clearance, short inferred foot
   plants and placement on the correct side of the body. Regularize changes and
   temporal acceleration. This is a soft contact correction, not a physics solver
   or full anatomical joint-limit system.
4. Blend in over 0.25 seconds and out between 4.6 and 5.4 seconds. Preserve the
   original stop/head-turn motion after 5.4 seconds.

The original hind legs already alternate approximately correctly. Their main
failure here is weak stride and placement, not simply an incorrect phase.

## Evidence and limits

| Measurement, 0.5–4.5 seconds | Original | Candidate |
|---|---:|---:|
| Far hind stride / near hind stride | 55.9% | 94.8% |
| Far front stride / near front stride | 71.3% | 84.8% |
| Far front foot centroid across its parent's body midline | 2 / 96 frames | 0 / 96 frames |
| Lowest far hind foot vertex, world Z | -0.017727 | 0.000085 |
| Lowest far front foot vertex, world Z | -0.017312 | 0.000106 |

Stride is peak-to-peak forward displacement of vertices dominated by each terminal
foot bone, relative to the root. Floor height is taken from the rest mesh. These
are plausibility diagnostics, not hidden-motion reconstruction accuracy. The
candidate explicitly targets similar stride amplitudes, so that improvement is
not an independent validation of the inferred gait. Hind lateral travel increases.
The midline check uses the parent body's local frame, not the scene's world X axis.

All body and near-leg rotation matrices agree to within 1e-15; all vertex positions
after 5.4 seconds are unchanged. Those conditions are asserted by the runner.
Front and opposite-side videos were rendered and sampled at 0.5, 1, 2 and 3.5
seconds: the hidden steps are fuller, but shoulder/neck distortion persists.
This is still a partial result. Foot-plant constraints do not prove no sliding,
and this experiment does not check every kind of self-collision.

The candidate GLB was reimported and baked across all 192 frames. It retains
36 bones, 7,753 vertices, 7,986 triangles, one material, one embedded image and one
animation. All positions are finite. Maximum vertex difference from its pre-export
Blender bake is 2.20e-6 world units. This verifies serialization, not motion quality.
Compact measurements: [far-leg-completion-results.json](far-leg-completion-results.json).

## Review and reproduction

Run from `/path/to/animagic`:

```sh
.venv/bin/python experiments/exp_far_legs.py
# Recompute motion and diagnostics without Blender previews:
.venv/bin/python experiments/exp_far_legs.py --no-render
```

Local artifacts under `experiments/out/far_legs/`:

- `comparison.mp4`: original left, candidate right; front top, previously hidden side bottom.
- `walking_completion.bvh` and `candidate.npz`: experimental motion.
- `candidate/front/animated.glb`: exported animation used for the reimport check.
- `deliverables/raccoon_walk_completed.glb` and `.bvh`: copies of the reviewed candidate.
- `reimport_checks.json`: export verification; `results.json`: motion diagnostics.

## Production direction

Use reliable visible tracks to determine timing and motion, then condition hidden
limbs on an appropriate gait prior, joint constraints and contacts. Estimate confidence
per limb and over time; reduce prior influence when reliable observations return.
Detect locomotion and its phase before enabling completion, and handle stopping
explicitly. An alternating prior is wrong for a bound, jump or many transitions.

Before changing defaults, test the shared solver path on the known-motion fox Walk
and Run cases and the biped diagnostic. Measure held-out 3D motion, contacts and
visible reprojection, and review the opposite angle. The biped's earlier refinement
regression remains unresolved. A true synchronized second view could add missing
evidence; the repository's independently generated split-view attempt did not
preserve coherent motion and should not be treated as calibrated multi-view input.
