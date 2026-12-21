# Direct run on a fresh Salvage humanoid rig

2026-09-11. The user authorized testing a qualified character rig plus direct
retargeting of a complete 3D run. The direct motion looks substantially more like
a run in the matched-camera comparison, particularly the arms. **Rig qualification
was not achieved.** The new automatic binding fails independent poses and strong
run deformations, so this remains a diagnostic candidate.

## What changed

The same original deckhand surface received an explicit symmetric 23-bone
humanoid skeleton. Knee and ankle pivots moved to z=0.195 and z=0.075, with hips
at z=0.33 in the existing model units. Rest landmarks are declared in
`profiles/salvage-humanoid-rig.json`; these were character-specific setup decisions,
not automatic anatomical landmark inference. Coordinates are X-left, Z-up,
forward -Y, with identity armature/object transforms.

Fresh Blender bone-heat weights were calculated on a welded temporary proxy and
transferred to the original surface. The first bind left 37 vertices unweighted.
They were localized to a small head region and filled explicitly from weighted
neighbors within 0.02 units; actual maximum transfer distance was 0.004883 and
donors were Head/Neck. The failed initial attempt remains recorded.

Independent leg probes then exposed conflicting crotch support from both thighs
and calves, aggravated by four-weight truncation. One anatomical correction
suppressed inappropriate calf/cross-leg support and imposed a smooth boot-support
transition. No animation frames or strain optimizer trained those weights. Both
fresh-heat and corrected-bind results are retained; the correction did **not**
qualify the skin and worsened some run strain.

The saved independent Soldier Run was directly retargeted using source segment
directions, body rotations and fixed target bone lengths. There was no video
reconstruction, hidden-limb completion or motion optimization. Authored cadence
is 0.7 seconds; output is 60 fps with two cycles and a closure key at frame 84.
One constant geometric-sole registration sets vertical placement. Contacts and
body clearance are not adapted or certified by that registration.

## Evidence

| Check | Result |
| --- | --- |
| Surface | 9,706 vertices / 9,862 triangles retained; bidirectional nearest-position error <=4.49e-7 model units |
| Texture | Original 4096×4096 decoded RGBA pixels match exactly |
| Retarget direction transfer | Eight primary segment errors <=1.21e-6 degrees at source samples |
| Closure | First/last R and t match exactly; exported loop starts at time zero |
| Export transfer | Final GLB reimports with matching mesh correspondence and passes roundtrip check |
| Ground check | No sampled penetration under declared constant registration |
| Rig qualification | Failed: corrected-bind full-limb probe peaks about 290% / 334%; fresh-heat peaks about 399% / 296% |
| Final deformation | Failed: worst actual run edge grows from 0.00391 to 0.04128 units at the crotch, about 957% strain |
| Temporal check | Failed: peak sampled acceleration about 8612% diagonal/s²; smooth continuous playback is not certified |
| Software | 135 tests pass; CLI help and diff whitespace check pass |

The generic motion checker labels the worst region `L_Foot`, but the actual edge
is near x=0.005–0.009, y=0.024, z=0.200: the crotch, not the sole. Anatomical
identity must not be inferred from the failing weight label. The run's deeper
flexion exposes a large binding/geometry failure that the attractive overall
motion cannot waive.

Blender's first animated export added one seam vertex (9,707 versus 9,706), causing
correspondence failure. The retained final export preserves the neutral mesh
payload while keeping animation and skeleton. Original failed export and report
remain in `anatomical/run/export` and `quality`; final evidence is under
`anatomical/run/retained_mesh`. The existing payload-preservation utility checks
skin joint order and materials, and actual reimport verifies the result.

Codex inspected matched front/side phase sheets and additional arms-down,
individual elbow, bilateral elbow and deep-knee articulation probes. The complete
motion brings the arms inward and coordinates them with the legs; belly/crotch
folds remain problematic. This is agent assessment, not user acceptance.
Normal and half-speed videos decode; direct-run previews omit the duplicate
closure frame. No target-engine test, subframe qualification, self-intersection
certification, physically verified contacts or cross-character generalization
is claimed. Matching loop endpoints alone does not prove smooth motion.

The saved `.blend` contains one character mesh, one armature, packed texture and
an editable baked FK action. The scene validator ran on the actual reimport.
It found no degenerate/invalid/loose geometry and preserved UVMap. Numerous
boundary edges and coincident seam vertices remain from the source surface;
these are not a watertightness or deformation-readiness pass. Collision and LOD
work were not part of this experiment.

## Artifacts and reuse

Root: `experiments/out/salvage_direct_run/`.

- [Comparison](../experiments/out/salvage_direct_run/review/comparison.mp4): previous reconstruction left, direct run right, each at native cadence.
- [Half speed](../experiments/out/salvage_direct_run/review/comparison_half_speed.mp4).
- [Editable Blender file](../experiments/out/salvage_direct_run/Salvage_Direct_Run.blend).
- [Diagnostic GLB](../experiments/out/salvage_direct_run/anatomical/run/retained_mesh/animated.glb).
- `protocol.json`, `surface_check.json`, `scene_validation.json`, `completion.json` and the final hash-bound workflow record preserve the evidence and failures.

Shared entry point: `animagic retarget-run RIG_DATA SOURCE_MOTION MAPPING OUT`.
It writes a new diagnostic motion/BVH and hashes, preserves existing output
directories, and uses explicit anatomy/source correspondence. The source cache
must include evaluated bone rotations/positions, rest heads and periodic timing.
This is separate from `run_concept`; it does not silently approve an unqualified
rig or replace production defaults.

The Blender helpers are `build_humanoid_rig.py` and `apply_declared_weights.py`.
The latter is a separate tool; the existing `replace_skin_weights.py` is unchanged.
Profiles and experiment scripts retain the specific setup for this character.

The result supports using complete 3D actions for standard locomotion. It does
not demonstrate a reliable first-attempt rig. The next required work is to repair
and qualify the lower-body binding/geometry with this motion frozen, including
crotch articulation and independent challenge poses. Re-running video recovery
or adding another motion prior would not resolve the demonstrated surface failure.
