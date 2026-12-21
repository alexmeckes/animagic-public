# SkinTokens seam-aware postprocessing test

**Repairing the rigging surface before postprocessing fixes this prediction's
failing limb probes. The goat still needs surface-continuity review.** No new
prediction or video was generated, and no production asset or setting changed.

## Controlled setup

The saved goat prediction from the [first test](skintokens-postprocess-test.md)
was reused. All variants retain the same skeleton, render geometry and triangle
indices. Both postprocessing calls use identical voxel coordinates at resolution
196 and the unmodified upstream `voxel_skin` operation. The control reproduced
the previous dense postprocessed weights exactly (maximum difference zero).

The conservative rigging copy joins exact coincident vertices only across
oppositely wound edges incident to two distinct triangles. Point-only contacts,
overlapping triangles and nonmanifold edges do not authorize joins. This joins
735 groups, reduces 7,977 render vertices to 7,177 rigging vertices, and reduces
connected components from 333 to 115. All 8,133 triangle positions are unchanged.
Raw weights agree within floating-point precision at every join.

Weights map back through saved surface and render indices, avoiding ambiguous
nearest-neighbor transfer. Vertex positions after skeleton alignment match within
0.000000379 world units, and triangle vertex sets match exactly. Only the original
GLB's joint-index and skin-weight buffers are rewritten. Geometry, normals, UVs,
indices, material definitions and embedded image bytes are verified identical
for every candidate. Every GLB was reimported in Blender and checked against its
intended weight table.

## Measurements

These measurements freeze the raw rig's exact limb regions, edges and 16
synthetic poses for every candidate. The existing peak distal edge-strain limit
is 25%. These maxima do not mean the entire limb stretches by that factor.

| Limb | Raw prediction | Ordinary postprocessing | Seam-aware postprocessing |
| --- | ---: | ---: | ---: |
| Front A (`bone_11`) | 266.52% | 0.13% | 0.39% |
| Front B (`bone_16`) | 211.36% | 337.74% | **7.76%** |
| Hind A (`bone_25`) | 13.14% | 0.51% | 10.05% |
| Hind B (`bone_30`) | 12.26% | 1.77% | 1.63% |

Front B's other-limb influence falls from 20.88% raw / 6.98% ordinary
postprocessing to **0.228%** with seam-aware processing. All four limbs pass the
existing qualification gate. Hind A improves relative to raw but regresses
relative to ordinary postprocessing; this is not a uniform improvement.

A fourth control averaged ordinary postprocessed weights across the same 735
seam groups. It removed disagreement inside those groups but left Front B at
337.74% strain. Repairing connectivity **before** postprocessing matters;
averaging afterward is insufficient on this example.

The previous test's 870% Front B score used upstream nearest-neighbor transfer.
This experiment's ordinary control is 338% because it preserves render indices.
Compare 338% to 7.8% to isolate the seam-processing change; do not attribute the
entire 870% reduction to welding.

## Remaining failure and workflow implication

All 735 joined seam groups have identical exported weights and zero separation
under the probes. Other coincident positions remain outside this conservative
map. Across all 1,223 coincident groups:

| Exported variant | Groups differing by >1 percentage point | Maximum separation, % of mesh diagonal |
| --- | ---: | ---: |
| Raw | 0 | 0 |
| Ordinary postprocessing | 669 | 8.81% |
| Average ordinary weights across known seams | 279 | 6.93% |
| Seam-aware postprocessing | 397 | **4.39%** |

The largest remaining separation is at vertices 904–906 during crouch, where
copies follow `bone_13`, `bone_12` and `bone_11`. Other large separations occur at
body/limb attachment regions. The two-sided comparison improves substantially
over ordinary postprocessing but retains attachment/surface distortion. The 397
count concerns exported top-four weights; the dense prediction count is 399.

**Experiment decision: `needs_review`, not promoted.** A passing distal-limb gate
can miss body attachment and surface separation. The workflow should eventually
record intended continuous surfaces during mesh preparation and check separation
under the same probes. Point contacts and separate overlapping parts require
classification before a broader weld is safe to automate. Blindly welding all
close vertices would not establish that classification.

This is evidence for mesh connectivity interacting with postprocessing, not proof
of a general SkinTokens failure. One goat, one prediction and synthetic poses do
not establish generalization to other meshes or hard clips. The existing rig gate
and production postprocessing default remain unchanged.

## Evidence and reproduction

Local artifacts: `experiments/out/skintokens_seam_test/`.

- `prediction_control.npz`, `prediction_seam.npz`: same prediction, different
  postprocessing surface. `surface.npz` retains the render-to-rigging map.
- `{raw,post,average,seam}_direct/rigged.glb`: textured candidates.
  `quality/report.json` and `pose_sheet.png` contain actual-GLB qualification.
- `comparison.png`: two-sided neutral, crouch and extension, four controls.
- `evaluation.json`, `remaining_contacts.json`, `topology.json`: measurements,
  remaining failure locations and surface audit.
- `voxels.npz`, `protocol.json`, `result.json`, `complete.json`, `pod_final.json`:
  voxel inputs, source hashes, upstream revision and lifecycle evidence.
- [Compact tracked results](skintokens-seam-results.json).

```sh
.venv/bin/python -m experiments.exp_skintokens_seams
.venv/bin/python -m experiments.evaluate_skintokens_seams
.venv/bin/python -m pytest -q
```

The runner reuses completed results. The successful remote attempt took 77.1
seconds including startup/downloads; postprocessing took 1.67 and 1.49 seconds.
It loaded neither model checkpoints nor a Blender server. The existing pod was
stopped and verified `EXITED`. A wrapper constructor error occurred before
postprocessing; its job/protocol records are retained. A local Blender re-export
trial introduced tiny position/normal roundoff, so the final experiment replaces
skin buffers instead; that trial is also retained.

Validation: 77 tests passed, including seam-map cases for shared edges, point-only
contacts and opposed coincident triangles. No generated motion was rerun or
certified by this test.
