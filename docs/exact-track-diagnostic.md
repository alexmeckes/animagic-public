# Exact-track fox diagnostic

The current reconstruction objective is a major source of the gap to the known
animation. Correcting the point tracks alone leaves substantial error. Removing
motion penalties allows the same rig and cameras to recover nearly the reference
motion. Foot-lock cleanup then moves it away again. This is an oracle diagnostic,
not a new production method; no production settings were changed.

## Results

All reconstruction runs start at rest, without ground-truth pose initialization.
Coordinates are exact projections of known mesh vertices. Cameras, query identities,
view weights, rig, and the shared refinement/cleanup path match the preceding
[SV4D fox benchmark](sv4d-fox-benchmark.md). Scores exclude frame zero and use mean
vertex distance as percent of mesh diagonal; lower is better.

| Exact-track condition | Iterations per pass | Before cleanup | After cleanup | Paws before cleanup |
|---|---:|---:|---:|---:|
| One camera, original masks | 300 | 2.0801 | 2.1357 | 2.4871 |
| Two cameras, original masks | 300 | 1.2579 | 1.3137 | 1.8882 |
| Two cameras, all queries retained | 300 | 1.2552 | 1.3017 | 1.6829 |
| All retained, root penalty removed | 300 | 0.9414 | 0.9848 | 1.7249 |
| All retained, motion penalties removed | 300 | 0.2784 | 0.3426 | 0.2278 |
| All retained, motion penalties removed | 1000 | 0.0114 | 0.2007 | 0.0027 |
| All retained, current penalties | 1000 | 1.2110 | 1.2679 | 1.6649 |
| Original masks, motion penalties removed | 1000 | 0.0207 | 0.2184 | 0.0481 |

For comparison, real CoTracker observations from the source plus real opposite
view scored 1.3599% before cleanup and 1.4169% after it. Replacing those coordinates
with exact projections, retaining original visibility/masks, gives 1.2579% and
1.3137%. This small change contrasts with the large gain from changing the objective.

At 300 iterations per pass, removing the motion penalties drops error from 1.2552%
to 0.2784%. More iterations with the existing penalties barely help (1.2110% at
1,000); without those penalties, 1,000 iterations reaches 0.0114%. The original
visibility/mask pattern also permits 0.0207%, so the result does not require retaining
every query at full weight. Exact coordinates for naturally occluded observations
still receive the existing 0.3 weight; this remains privileged oracle information.

The root-penalty ablation alone improves 1.2552% to 0.9414%. Other penalties also
matter in aggregate; this experiment does not isolate their individual effects.
The solver currently penalizes root translation and acceleration in raw rig units,
while some other terms divide distances by mesh diagonal. That is a concrete place
to investigate scale-dependent weighting; scale invariance has not been tested here.

Cleanup raises the nearly exact full-query result from 0.0114% to 0.2007%, and paw
error from 0.0027% to 0.5036%. With original masks, it raises overall error from
0.0207% to 0.2184%. It is enforcing inferred stance and belt motion, rather than
preserving the original authored gait. This measures fidelity to that gait, not
whether the native animation itself has physically perfect contacts.

## Visual comparison and export checks

`experiments/out/exact_tracks/review/comparison.mp4` shows four columns:

1. Native known animation.
2. Exact two-view tracks with current penalties, 300 iterations, before cleanup.
3. Exact two-view tracks without motion penalties, 1,000 iterations, before cleanup.
4. The same third-column solve after foot-lock cleanup.

The source and opposite cameras form two rows. Columns two and three differ in both
penalties and iterations; the same-iteration controls above separate those effects.
The 21-frame sequence repeats four times for a seven-second, 12 fps, 1536×768 review.
The rendered third column closely matches the reference in the inspected frame.
All six candidate renders have baked vertex positions checked against their solver
poses over all 21 frames. The selected third-column GLB was reimported and checked
at its actual key times: 1/12 through 21/12 seconds, corresponding to Blender 24 fps
frames 2, 4, …, 42. Its 24 bones, 1,728 vertices, material and animation survive.
Numeric bake/reimport errors are recorded in [exact-track-results.json](exact-track-results.json).

Before solving, a separate representability check confirmed that the solver rig can
express the known mesh motion to within 0.000026% of mesh diagonal at the worst vertex.
The native animation translates the hip underneath two unweighted wrapper bones;
that common translation can be expressed by the solver's root translation. The check
maps it accordingly. These known rotations/translations are used only to validate
the representation, never to initialize a reconstruction. The mesh, skin weights,
materials and bone hierarchy were preserved throughout.

## Interpretation and next work

This changes the order of work suggested by the previous benchmark. First calibrate
the reconstruction objective so strong, accurate observations are not overwhelmed
by motion priors. Keep this exact-track case as a recovery benchmark, investigate
root scale normalization and the individual angular penalties, and make foot locking
conditional on reliable contact evidence. Then validate the changes on noisy tracked
Walk, Run and the biped regression before revisiting generated-view correspondence.

Do not disable all priors globally on this evidence. These observations are exact;
SV4D still changes shape and supplies sparse/inconsistent matches. Regularization
can remain useful there. The diagnostic establishes recoverability and identifies
an objective/cleanup problem; it does not establish a robust replacement setting.

## Reproduce

Work in `/path/to/animagic`; the original assets and cached
benchmark observations live there. No fal, RunPod, or generation calls are needed.

```sh
.venv/bin/python experiments/exp_exact_tracks.py --labels \
  single_masked two_masked two_full two_full_free_root \
  two_full_data_only two_full_data_only_1000 two_full_1000 two_masked_data_only_1000
.venv/bin/python experiments/render_exact_tracks.py
```

The scripts cache per-case outputs. Archive `experiments/out/exact_tracks/` before
changing experimental settings and rerunning. Full stage poses, BVHs, per-foot
metrics, GLBs, and review evidence remain in that ignored output folder. Validation
for this change consists of the eight executed diagnostic cases, the representability
check, pose-bake comparisons, GLB reimport, preview inspection and Python compilation.
Production code and defaults remain unchanged.
