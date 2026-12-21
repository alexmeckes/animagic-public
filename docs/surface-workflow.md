# Surface repair and the next generalization test

**Surface attachment repair is working on the saved goat. The goat is not yet
qualified for arbitrary animation, and the unseen-model test has not started.**
The full-action test still finds upper-leg deformation, despite substantial
improvement from motion constraints. No new model, video, tracking request or
GPU job was submitted in this iteration.

## Workflow changes

`animagic/surface.py` now supplies the same attachment analysis to rig
qualification and final exported-motion inspection:

1. Match boundary edges within 0.01% of mesh diagonal. A match must be unique,
   oppositely directed, inside the same render object, and have compatible
   adjacent face normals. Limit cluster diameter to prevent chains of proximity
   matches from joining a large area.
2. In a repair, optionally preserve an explicit **pre-repair bind contract**:
   coincident copies with identical original weight vectors already move
   together, so postprocessing must preserve that coupling. The candidate's
   weights cannot supply this evidence. Different original weights or distinct
   render objects do not authorize a join.
3. Treat other coincident contacts as uncertain. Check their separation and
   require review if it grows; do not silently weld them. A much smaller
   0.0001%-of-diagonal tolerance keeps export roundoff from hiding these contacts.
4. Measure separation growth beyond the original rest gap over all inspected
   frames. More than 0.05% of mesh diagonal fails the continuity check.

The render mesh remains unchanged. A separate rigging surface averages positions
inside authorized groups, runs the pinned SkinTokens voxel postprocessor, then
maps weights back to the original vertices. The goat export changes only the
joint-index and weight buffers. Geometry, normals, UVs, indices, material
definitions and embedded texture bytes were checked for exact preservation.

Rig policy version 2 also records and gates whole-limb deformation, including
upper-leg blends, using the existing final-motion 25% edge-strain limit. Previously
the rig gate inspected only the distal quarter while final motion inspected the
full inferred limb. This inconsistency let the repaired goat pass preparation
before the action test exposed damage farther up the legs.

These are conservative diagnostics, not anatomical certification. The broader
test also flags the existing fox's upper arms; it previously passed the narrower
gate. That change needs review/calibration against known good motion before
interpreting every upper-limb flag as visible damage. No thresholds were loosened
to pass this goat. Cross-object attachments and semantic part identity are not
automatically certified.

## Goat results

All work reused the raw prediction from the earlier
[paired test](skintokens-postprocess-test.md), the saved voxel coordinates, and
the original 192-frame video tracks at 24 fps. No skeleton was resampled.

The new continuity check flags the earlier seam candidate at **4.77%** maximum
growth on edge-supported attachments. After the expanded repair, intended
attachments and uncertain coincident copies stay together to numerical precision
in both the synthetic probes and actual motion.

The saved video was refitted using the existing 300-iteration two-pass solver
and lock cleanup. That took 307 seconds locally. Continuity and GLB roundtrip
passed, but full-limb deformation, contacts and the ending failed. This separates
two problems: fixing split copies does not remove abrupt weight gradients inside
triangles or make the recovered motion physically valid.

| Stage | Worst whole-limb edge strain | Floor / acceleration / ending | Decision |
| --- | ---: | --- | --- |
| Repaired rig, shared motion refit | 648.4% | All fail | Needs review |
| Motion constraint trial | 42.2% | Floor and acceleration fail; ending passes | Needs review |
| Smoothed constraint candidate | 45.1% | All three pass | Retained for visual review; needs review |

The retained candidate still fails the 25% strain limit on all four inferred limb
regions, plus slip/sole-spread checks on one front paw. Peak edge strain measures
a local edge relative to rest length, not the entire leg stretching by that
factor. Its actual exported GLB was reimported, and textured renders were
inspected from both sides at start, rear-up, return and settled ending.

The constraint trials optimize leg rotations and root height while retaining the
recovered body trajectory. They include an explicitly authored settle from
6.0–6.75 seconds; the retained version also smooths the trajectory with a
1.5-frame quaternion filter before projection. They do not claim the source
video supplied a perfect stop. The source's missing quarter-turn remains missing.

Additional diagnostics using bone-segment distances and surface diffusion
regressed deformation and were rejected. A subsequent all-edge motion projection
also regressed and was rejected. One superseded final projection overlapped an
interrupted attempt; that directory is debugging evidence only and is not a
review deliverable. None of these trials changed production skinning defaults.

## Deliverables and current boundary

Local experiment root: `experiments/out/goat_surface_repair/`.

- `rigged.glb`, `rig_data.npz`, `prediction.npz`, `surface.npz`: repaired surface
  candidate and provenance. Its **current** rig report is `needs_review` because
  the expanded whole-limb probes fail, despite continuity passing.
- `motion/`: the shared saved-track refit and actual-export quality report.
- `motion_guard_polish/animated.glb`: retained motion candidate, **not approved**.
- `review/comparison.png`: textured actual-export views at five times from both
  sides. Camera files and render logs accompany the individual frames.
- `result.json`, `existing_rigs.json`, and
  [tracked results](surface-workflow-results.json): measurements and status.

The next milestone remains a rig/motion combination that passes the full limb
and attachment checks without concealing the action. The unseen-model/full-pipeline
test remains **pending that milestone**. Running another generated asset before
it is met would bypass the workflow we just established.

The `SurfaceRigBackend` and remote wrapper under `experiments/` are unexecuted
preparations for that future test. They are not wired into production defaults,
and cloud behavior has not been validated. The local attachment module and gates
are implemented and tested.

## Reproduction and validation

```sh
.venv/bin/pytest -q
.venv/bin/python -m experiments.repair_goat_surface
# This returns needs_review under the expanded whole-limb gate.
# Saved motion results are reusable; a new refit requires passing rig qualification.
.venv/bin/python -m experiments.refit_goat_surface
```

84 tests pass, including a rigid-triangle tear missed by internal edge lengths,
near-seam matching, separate objects, opposed shells, ambiguous point contacts,
scale invariance, export roundoff, preserving reference bind coupling, and
upper-limb damage hidden from a distal-only region. Final export inspection
includes the attachment implementation hash. No production asset was overwritten.
