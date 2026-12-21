# Raccoon dense hybrid: rigid paw shape test

2026-09-16. **Diagnostic completed; rejected as a replacement for the dense hybrid.**
The user called the existing hybrid “not bad” but found its paws insufficient.
This one bounded experiment tests shape preservation separately from foot placement.
The immutable baseline remains `experiments/out/raccoon_actionmesh_dense/candidate.npz`.

The novel-motion video reconstruction path reuses the saved ActionMesh walk and
original raccoon geometry, UVs and material. No GPU, SAM, SkinTokens, Sol, video or
tracking inference ran. Existing rig weights identify four distal regions only;
animation remains a 31-target morph asset with no skeletal animation.

Each frame fits the original paw core to the baseline core with a proper rigid
Kabsch transform, without scaling. The core centroid is preserved exactly. The
existing four bone-weight >0.65, rest-height <0.14 masks remain frozen. A smoothstep
blend falls to zero over 0.08 model units of rest-surface graph distance, using the
baseline graph including its short seam links. The four influence regions do not
overlap. This is a shape prior, with no temporal filter, foot flattening, ground
lock or phase adjustment. It suppresses real toe articulation as well as collapse.

## Result and rejection

All four cores preserve original edge lengths to numerical precision. Paw centers
change by at most 1.38e-15 model units, and forward/back ranges are unchanged.
The 5,889 vertices outside the paw/ankle influence remain bitwise unchanged.
Opening and global rigid-motion controls pass below 1e-6. Maximum local correction
is 13.13% of character height; whole-sequence p95 is 1.18%.

However, transition-region p95 log edge strain increases **30.8% at the left front
ankle and 101.4% at the right front ankle**, exceeding the predeclared 25% allowance.
Hind transition increases are 12.8% and 17.4%. These are strain changes, not visual
quality percentages. The simple positional blend transfers deformation into the
ankle rather than distributing it through a coupled articulation model. No tuning
sweep or second candidate was run after the failure.

Codex inspected matched-camera before/after sheets covering both sides of all31
native poses and enlarged frames18/28. Paw shape changes are modest at full-body
scale; downward-pointing feet remain around frames17–19 and27–30. The overall
stride, head, torso and tail remain the baseline. This does not establish planted
foot support or resolve ankle pinching. Frame-sequence inspection is distinct from
independently watched real-time playback. No user feedback on this trial exists yet.

## Delivery evidence

Artifacts are in `experiments/out/raccoon_actionmesh_dense_paws/`: candidate and
fixed-region arrays, protocol and metrics, `raccoon-dense-paws.blend`/`.glb`, normal
and half-speed comparisons, inspection GIF, closeups, delivery check and hash-bound
workflow review. The comparison is **baseline left / paw trial right**, with both
sides at the original8fps. GIF repetition does not establish a seamless loop.

Original authoring UVs and face indices remain exact. Export contains31 morph
targets, zero skins and texture pixels identical to the original GLB. Blender
reimport of all31 timestamps has maximum surface error4.11e-8. Frozen input hashes
are unchanged. Target-engine playback, subframe contacts, intersections,
watertightness, loop acceptance and held-out generalization were not tested.

Reproduce with `repair_actionmesh_dense_paws.py`, `render_actionmesh_dense_paws.py`
(Blender), `package_actionmesh_dense_paws.py`, `validate_actionmesh_dense_paws.py`
(Blender), and `audit_actionmesh_dense_paws.py` in `experiments/`. Output directories
must be preserved or a distinct directory selected before another experiment.

The next useful evidence is paw orientation and support-phase review against the
saved source. Any correction should fit paw orientation and ankle attachment
together while bounding changes to stride and body motion. Rigidity alone does
not fix placement; another unchanged GPU run would not isolate this failure.

The [source-phase paw/ankle follow-up](raccoon-actionmesh-paw-orientation.md)
improves visible flat-paw orientations with a coupled collar solve, but still
fails the frozen right ankle strain checks. Both trials remain diagnostic.
