# Dense ActionMesh motion on the original raccoon surface

2026-09-16. **Hybrid transfer completed and retained for comparison.** It keeps the
original mesh, UVs and material while following dense recovered surface motion.
Paw and tail deformation, support and temporal quality remain unresolved. The
user considered both generated-mesh quality and prior skeletal-transfer motion
insufficient; neither is promoted by this experiment.

## Frozen source and method

This uses the saved 31-frame, 8 fps ActionMesh walk (0–3.75 seconds), the original
raccoon asset, the reviewed Sol anatomy and the temporary landmark-aligned donor
from the material-transfer trial. No new model, video, Sol annotation, cloud GPU,
SAM or SkinTokens inference ran. The existing rig is used for source geometry and
registration only; no bone rotations or skinning animate the delivered candidate.

An internal positional weld yields 6,527 control locations from the original
7,753 UV-split vertices. Each control follows a fixed 64-vertex neighborhood on
the source surface. Reference-side filtering reduces cross-side correspondence.
Weighted proper rigid fits provide dense local rotations and translations; their
stretch is omitted. The original shape offset from the source-aligned donor is
transported through each local transform. All correspondence is frozen at frame
zero, with the original opening geometry retained exactly.

An unconstrained dense field is saved. A screened edge-reconstruction solve then
balances those positions against rotated original rest edges, with data weight
0.25. This discourages stretching without a hard volume, contact or joint-length
constraint. It is not temporal smoothing and does not impose skeletal motion.

The initial graph exposed an important original-mesh issue: 49 connected
components and many nearly coincident but disconnected boundary vertices after
the narrow positional weld. The first result opened visible seams despite passing
its numeric gates. `attempt1-seam-gaps/` retains that failed result and the exact
hash-matching source script. The second attempt added eight-neighbor links within
0.01 model units, but uniform link weights were still too weak; it remains in
`attempt2-weak-seam-links/`. The final graph weights short links by
`max(1,min(1000,(0.01/rest_length)^2))`, substantially reducing the openings. The
unconstrained motion field is bitwise identical across these connectivity repairs.
Virtual links can couple nearby surfaces and require visual review; this is not
a universal graph or solver default.

The internal controls are expanded back to the exact original vertex/face/UV
layout. The original material and texture are retained, with no texture rebake.
Shading normals are recomputed for the deforming surface. Animation is delivered
as 31 morph targets on the original mesh, without a skeleton. The original rigged
source remains intact separately.

## Measured result

Relative to the unconstrained dense field, the final solve reduces the 95th
percentile absolute log edge strain by **46.6%**, while retaining **96.4–100.4%**
of four fixed distal paw regions' forward/back range. This passes the frozen
30% strain-reduction and 85–115% paw-range gates. These numbers are neither
perceived-quality percentages nor 3D accuracy scores. They do not compare directly
against the different ActionMesh topology or claim superiority to the skeleton.

The original opening geometry and an exact rigid-motion control pass below
1e-6 model units. Blender GLB reimport reproduces all native poses with maximum
error 4.11e-8. Export checks confirm 31 morph targets, no skin, original UVs and
face indices in the authoring mesh, and embedded texture pixels identical to the
original GLB. Target-engine rendering, gameplay, contacts and loops were not tested.

Codex inspected both sides of all 31 frames as image sequences. The original face
and overall identity remain recognizable, with alternating stride and tail motion.
The pronounced seam openings from the first trials are reduced. Paw curling,
residual surface folds and tail kinks remain, particularly frames 17–19 and 27–30.
Some of those locations coincide with source collapse. Ground contact is unsolved;
there is no calibrated ground plane or loop closure. Native 8 fps retains visible
sampling steps. This is frame-sequence review, not independently watched real-time
playback or user acceptance.

## Delivery and next evidence

Artifacts: `experiments/out/raccoon_actionmesh_dense/`, including
`raccoon-dense-transfer.blend`, `.glb`, `candidate.npz`, `unconstrained.npz`,
`correspondence.npz`, `metrics.json`, `delivery-check.json` and a hash-bound
`workflow-review.json`. The comparison shows textured generated ActionMesh,
original-mesh dense hybrid, and prior original-rig skeletal transfer, in that order.
It includes normal-speed video, half-speed video and a repeating inspection GIF.

Scripts: `transfer_actionmesh_dense.py`, `render_actionmesh_dense.py`,
`package_actionmesh_dense.py` and `validate_actionmesh_dense.py`. Preserve the
reviewed candidate before any further experiments. If continuing, isolate distal
paw/tail correspondence and failed-source regions with fidelity and stride bounds.
Do not treat texture preservation or a passing strain score as motion acceptance,
or rerun unchanged GPU inference to address transfer-stage errors.

## Paw-shape follow-up

The user subsequently described this hybrid as “not bad” while noting paw issues.
The [rigid paw trial](raccoon-actionmesh-dense-paws.md) preserves paw shape and
center paths but fails front-ankle transition checks. It remains diagnostic; this
dense candidate is still the preferred comparison baseline.
