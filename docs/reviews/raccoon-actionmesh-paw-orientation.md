# Raccoon paw orientation and coupled ankle test

2026-09-16. **Partial visual improvement; rejected as a qualified repair.** This
continues the original raccoon walk, preserving the preferred dense hybrid and
previous failed rigid-paw trial. The near-source forepaw reads flatter in the
problematic late poses, but right ankle strain remains beyond the declared gate.

## Source evidence and bounded change

The saved 31 ActionMesh input frames were inspected as three source sheets before
fitting. Color identity and repeated extension events associate the near yellow
forepaw with the negative-X/right target paw and the far blue forepaw with the
positive-X/left paw. The positive-X comparison camera is therefore not the same
physical side as the source, despite older preview wording. The new comparison
uses explicit +X/-X labels. This registration is inferred from observed phases;
it is not an independently calibrated camera or anatomical identity measurement.

Some downward paw orientations are appropriate: the far blue forepaw points down
while swinging around frames18/28. Flattening every foot would erase source motion.
`source-review.json` freezes per-paw frames where the visible paw appears roughly
horizontal, with quarter-weight adjacent transitions. Far hind support is too
uncertain to impose an orientation target. These are manual appearance annotations,
not ground-contact truth or a reusable automatic phase detector.

For this one candidate, the paw's original rigid shape is fitted around its frozen
baseline center. World-X pitch receives a bounded correction toward horizontal in
marked phases: 75% of the pitch error, capped at35 degrees. Swing motion outside
those windows has no orientation target. The original frame zero remains exact.

Ankle deformation is fitted jointly across a wider 0.18-unit geodesic collar.
Twelve fixed local/global ARAP iterations use original rest edges, the baseline's
short seam links and positional data weight0.25. Paw cores and the outside boundary
are fixed; interior vertices distribute the bending. This replaces the previous
simple positional blend. It does not adjust ground placement, smooth timing or
rerun inference. A complete rig is not used to animate this candidate.

## Measured outcome

| Check | Result |
| --- | --- |
| Marked-phase mean absolute pitch relative to horizontal prior | 13.79 → 3.61 degrees |
| Paw center and stride preservation | Exact to numerical precision; all ranges unchanged |
| Original shape within four rigid cores | Preserved to numerical precision at native frames |
| Protected upper/body surface | 5,241 vertices bitwise unchanged |
| Maximum surface correction | 9.67% of character height |
| Broad collar strain ratios, left front/right front/left hind/right hind | 0.920 / 1.153 / 0.897 / 1.041 |
| Frozen small ankle-region strain ratios in the same order | 1.070 / **1.884** / 1.114 / **1.502** |

The broader collar passes its allowance, but the right front and right hind small
regions exceed the frozen1.25 ratio limit. Broader averages do not waive those
failures. Horizontal-pitch improvement is satisfaction of a fitting prior, not
independent 3D recovery accuracy. Front surface acceleration p95 rises by about
1.3% and0.7%; hind values slightly decrease. This is not a stutter reduction pass.
Minimum mesh Z remains negative; no calibrated contact acceptance is claimed.

Codex inspected both views of all31 candidate/baseline poses, plus closeups18/28
and the full source sheets. The near forepaw reads flatter in those late poses,
while the far forepaw retains its source-like downward swing. Broad stride and
body identity are preserved. Ankle pinching remains, particularly on the right.
This is image-sequence review, not independently watched real-time playback.
The five listed transition-review frames were already seen in the source and are
explicitly **not** independent held-out evidence. No new user acceptance exists.

## Delivery and limits

`experiments/out/raccoon_actionmesh_paw_orientation/` contains `candidate.npz`,
fixed regions and phase labels, source sheets, the protocol/metrics, the original
material morph asset `raccoon-paw-orientation.blend`/`.glb`, both-speed comparisons,
an inspection GIF, closeups, and hash-bound delivery/workflow reviews.
The comparison is baseline left and candidate right, with +X and-X rows.

Original authoring UVs and faces remain exact, and embedded texture pixels match
the original rigged GLB. Export has31 morph targets and zero skins. All31 native
Blender reimport poses match with maximum error4.11e-8. Actual fitted surface pitch
agrees with the requested correction. All frozen geometry and source-frame hashes
remain unchanged. No new GPU, SAM, SkinTokens, Sol or video generation ran.

The original disconnected topology is retained. Engine playback, subframe shape
rigidity, crossings, actual support and seamless looping are unqualified. Linear
morph interpolation between rigid native samples is not itself rigid motion.
The original dense hybrid remains the preferred baseline; this is a diagnostic
comparison, not a new default or a completed game animation.

Reproduction scripts in `experiments/`: `fit_actionmesh_paw_orientation.py`,
`render_actionmesh_paw_orientation.py` (Blender),
`package_actionmesh_paw_orientation.py`, `validate_actionmesh_paw_orientation.py`
(Blender), and `audit_actionmesh_paw_orientation.py`. The output directory also
contains source-review sheets prepared from the frozen input comparison crops.
Preserve the completed directory before a different experiment.

Next, inspect the right ankle region boundaries and whether the fixed paw-center
constraints permit a clean attachment before changing another solver parameter.
Keep orientation evidence, placement and surface deformation as separate checks.

The user subsequently called this result “pretty good” and requested a new animal
and animation test. This is positive visual feedback; the recorded strain and
contact limitations remain. The next case is a fresh beagle dog doing a brisk trot.
