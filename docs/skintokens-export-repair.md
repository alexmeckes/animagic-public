# SkinTokens armature export repair

The `Deckhand_Humanoid` export blocker is fixed in the guarded service adapter.
The saved Salvage character now passes real load/export/reload requests on the
existing GPU pod, both for native reconstruction and for `use_origin=True`, which
retains the loaded textured mesh. No model prediction or motion fitting ran.
This is an exporter repair, not acceptance of the character's animation.

## Root causes and change

Upstream `make_asset` used an armature data-block's name to find a scene object.
When creating an armature, it also assumed the requested asset name was already
the new object's actual name. Blender keeps these names separately and suffixes
names on collisions. Selecting an unrelated object with a matching name could
also target the wrong object for parenting or transforms.

The adapter now obtains an existing scene armature object directly, or captures
the active armature immediately after creation. It uses that reference for
parenting, world transforms and animation setup, and explicitly makes it active
for the parenting operator. The requested name is applied to a new object without
using it as a subsequent lookup key. Orphaned armature data does not masquerade as
an existing scene rig.

The small-mesh regression exposed a second defect: upstream removed weights for
`range(990)` regardless of mesh size. Blender 5.1.1 crashed in that operation on
the three-vertex fixture. Larger meshes can retain old influences beyond vertex
989 when rebinding to a limited set of influences. The repair clears the actual
mesh vertex range instead. It does not optimize or smooth weights.

Both changes run in memory through `animagic/remote/skintokens_bpy_start.py`.
The on-disk upstream checkout and checkpoint stay unchanged. The parser adapter
requires upstream `src/rig_package/parser/bpy.py` SHA256
`ac186556d424b2581d0127e579440e605909f2420ae9e48bf8f401db31114a39`;
the existing spec adapter retains its separate source hash guard. Unknown source
versions fail before importing heavy dependencies. Source commit:
`273b691d35989d71cd17ff2895fdc735097b92d1`.

## Validation

The original parser reproduces the named-object KeyError in a local Blender
fixture. Four repaired cases pass in Blender 5.1.1: a named new rig, name collision
plus orphan armature data, differing existing object/data names with a decoy
object, and 1,002-vertex rebinding that must clear old influences beyond 990.
Checks verify actual parent/modifier references, world transforms and weights.
Initial harness errors and the pre-repair vertex-removal crash are retained in
the output directory; they are not counted as successful tests.

The actual remote saved-character input SHA256 is
`33765bba7fe31c010d89cb05125691f3104d759698b8c60e38892b5741c87e3e`.
It has 9,706 source vertices, 9,862 triangles and 23 joints. Export splits some
render vertices; a triangle/corner bijection covers every original vertex and
checks geometry and weights without a nearest-position guess.

| Actual export/reload | Native | Retained mesh |
|---|---:|---:|
| Maximum position error, source units | 2.3842e-7 | 2.3842e-7 |
| Maximum absolute weight error | 1.1921e-7 | 1.1921e-7 |
| Maximum joint-position error, source units | 1.7906e-7 | 1.4409e-7 |
| Maximum rest-matrix element error | 6.5565e-7 | 7.7486e-7 |
| Armature-world matrix error | 0 | 0 |
| Joint names/hierarchy and triangle count | preserved | preserved |

The retained GLB's 4096×4096 texture matches the source RGBA pixels exactly.
Native reconstruction is a geometry/binding test and does not claim source
material preservation. These are neutral-file checks; no new animation playback,
contact, deformation, engine, subframe or generalization acceptance is inferred.
The earlier conditioned-binding and compression rejections remain in force.
The nearest-neighbor transfer routine was not exercised or qualified by this test.

The real service started in 46.19 seconds in this run. The whole smoke run,
including resume, I/O, evidence retrieval and stop, took 100.74 seconds. Storage
cache conditions are uncontrolled; this is not an end-to-end inference benchmark.
The log confirms the armature fix is active and neither TokenRig nor Transformers
was imported in the Blender service. Pod final state is `EXITED`.

## Workflow integration

Regular rig jobs and the conditioned experiment now use the same backend service
launcher. `ANIMAGIC_RUNPOD_LAZY_BPY_START=true` is enabled in this project's ignored
local `.env`; the shared default remains opt-in for other deployments. Per-job
startup receipts are retained on failure as well as success. When upgrading the
adapter, start from a stopped pod: an already-ready service is explicitly marked
`unverified_existing`, and is not silently replaced or counted as a new patched
service. There is no resident paid GPU left running.

Running the completed conditioned experiment again was verified to return its
saved result locally, without a new service job or prediction. A future inference
run can use the repaired service, but this test does not establish the quality of
the full conditioned transfer pipeline.

Artifacts: `experiments/out/skintokens_armature_fix/`, including original and
patched fixture reports, `rpc/attempt.json`, both GLBs, serialized RPC responses,
`rpc/extra_checks.json`, startup log and exact executed scripts. `completion.json`
binds the evidence hashes and records deployment state. The full local suite
passes 169 tests; the four Blender cases are additional executed checks.

Reproduce with the inspected upstream checkout and a fresh output directory:

```sh
.venv/bin/python -m experiments.smoke_skintokens_startup \
  --upstream /path/to/pinned/SkinTokens --out experiments/out/new_export_smoke
```

This command starts only the existing stopped pod, performs no inference, saves
the outcome, and stops the pod in `finally`. Existing trial receipts prevent an
accidental rerun into the same output directory.
