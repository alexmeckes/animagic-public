# Goat repair candidate

The goat now has a separate repaired rig and an eight-second animation candidate.
The front-leg skinning improves substantially, floor penetration is removed, and
the animation settles into a held standing pose. **It remains `needs_review`: it
is not fully deformation-ready or a validated general pipeline repair.**

## Changes

- Remove other-limb influences from the lower front legs. Smooth weights along
  welded mesh-surface adjacency, so separate legs cannot exchange weights across
  empty space. Limit the result to four influences per vertex.
- Restrict the blend to the lower front legs. The first full-leg diffusion trial
  worsened hip strain; the final version retains the original upper/hind weights.
- Preserve the recovered joint motion through six seconds, then ease toward a
  standing pose and hold from 6.75 seconds. This ending is deliberately authored;
  it is not claimed to have been recovered from the source video.
- Apply a small upward root-height envelope to clear the original inferred floor.
  It moves the whole character without altering limb shape. Maximum lift is
  recorded in the result JSON. Clearance does not establish planted foot contact.

The original generated model, prepared rig, source video, tracks, and animation
remain untouched. A more ambitious constrained pose trial was rejected: it reduced
penetration but increased leg strain. Its artifacts remain separately labeled.

## Actual exported GLB checks

| Measurement | Original | Repair candidate |
| --- | --- | --- |
| First front-leg peak edge strain | 425.29% | 112.14% |
| Second front-leg peak edge strain | 253.15% | 123.35% |
| Hind-leg peak edge strain | 84.43% / 41.41% | 84.44% / 41.41% |
| Floor penetration (% rest diagonal) | 2.138% | 0%; passes |
| Final-second peak speed (% diagonal/s) | 40.94% | 0.00041%; passes |
| Export/reimport error (% diagonal) | 0.0000675% | 0.0000584%; passes |

Both fixed-camera directions were rendered from the actual GLB. Raised, landing,
and ending frames were inspected. The front hoof silhouette has less local
pulling, and the recognizable action remains. Residual bending and sole alignment
problems remain visible. Peak strain is sensitive to short edges; the measurements
do not replace visual review.

The rig retains 7,977 vertices, 8,133 triangles, 35 bones, its original faces,
material and packed texture, UV map, coordinate convention, and scale. There are
zero unweighted vertices. Rest-vertex differences after export are sub-micrometer
in the existing coordinate scale. The Blender scene validator finds no degenerate
faces, loose vertices/edges, or non-manifold edges. Existing split seam vertices
and boundary edges remain; this repair does not claim watertight retopology.

The strict gate still fails regional deformation, sole spread, some foot sliding,
and abrupt acceleration. The missing quarter-turn is also not supplied by this
repair. Broader extreme-pose coverage and source-action fidelity remain unproven.
All 62 existing tests pass; no defaults or other character assets were changed.

## Deliverables

All paths below are under `experiments/out/goat_repair/`:

- `final/animated.glb`: final animation repair candidate.
- `goat_repaired.bvh`: matching edited motion.
- `goat_repaired.blend`: editable neutral repaired rig; this file is not animated.
- `rigged.glb`, `rig_data.npz`: repaired neutral rig and reimported solver data.
- `review/before_after.mp4`: original versus candidate from identical cameras.
- `weights_only/animated.glb`: weight repair with the original animation unchanged.
- `final/quality/report.json`: actual export checks, with per-frame failures.
- `scene_validation.json`, `result.json`: scene audit, hashes, provenance and limitations.
- `constraint_trial*`, `polished/`: rejected constrained-motion experiment, not the final candidate.

[Compact results and hashes](goat-repair-results.json) are tracked in the repository.

## Reproduction

Run from `/path/to/animagic`. No cloud services are needed.

1. `python -m experiments.repair_goat` writes the repaired weight table.
2. Run Blender `replace_skin_weights` with original `runs/goat-fresh/rig/rigged.glb`,
   repaired `weights.npz`, and separate output `.blend`/`.glb` paths, then
   `export_rig_data` on that output. Both exact invocations are in the saved logs.
3. `python -m experiments.finalize_goat_repair` writes and checks the final animation.
4. Render with `experiments/blender_review_export.py --fixed-camera` using the
   original review camera JSONs. The comparison never follows the root or shifts
   the review floor to hide penetration.

Use `.venv/bin/python` for repository Python commands. The optional rejected trial
is reproducible with `python -m experiments.repair_goat_motion`; it is not part of
the accepted candidate assembly.
