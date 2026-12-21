# Contact cleanup on cached motion

This records the first contact implementation at `5f1f37e`. The current optional
policy additionally limits paw twisting and permits a small grounded body lift;
see [paw-deformation.md](paw-deformation.md) for that correction and newer results.

The opt-in `contact` cleanup fixes the substantial paw penetration and most of
the ending root drift in the hard raccoon jump. It is **not promoted to the
default**: the strict full-second settled check still fails, and known-animation
fidelity regresses. The original frozen hard-jump run remains untouched.

## What changed

`animagic/stages/contact_cleanup.py` merges low mesh regions by limb hierarchy:
four paws for both quadrupeds, two for the biped, including auxiliary twist bones.
It uses one rest-pose ground plane and world-space distance normalization.
The contact samples identify a sole; collision checks include all leg vertices,
because the side of a rotated paw can touch the ground during a crouch.

Contact cleanup adjusts local leg rotations while preserving the incoming body
motion. It does not repeat the whole-body noisy-track solve. Only inferred stance
feet supply treadmill velocity. Unknown contact gaps add no travel; confidently
airborne intervals can carry the preceding takeoff velocity, without interpolating
future landing motion backwards. The recovered jump arc is retained.

A terminal stop requires persistent quiet paw geometry and visible image-track
evidence. It can begin anywhere in the clip. Body and leg rotations blend into
their stable pose, and all subsequent planted frames share a single leg correction.
Head, ears, and tail retain their recovered local motion. No fixed "last second"
freeze, gait mirroring, new generation, new tracking, or ground-truth pose fitting
is used in this cleanup pass.

## Reproduce

Run from `/path/to/animagic`:

```sh
.venv/bin/python experiments/exp_contact_cleanup.py
.venv/bin/python experiments/render_contact_cleanup.py
.venv/bin/pytest -q
```

These scripts use local cached inputs and write only under
`experiments/out/contact_cleanup/`. The experiment runs the same policy and
iteration budget on jump, walk-to-stop, fox Walk, fox Run, biped Walk, and the
previous exact-track fox diagnostic. Input and policy hashes are recorded.
Ground-truth vertices are used for scoring only; the exact-track diagnostic retains
its previously established oracle-observation status.

To select the policy in the production/shared-validation path, use
`Settings(cleanup='contact')` or `ANIMAGIC_CLEANUP=contact` for a fresh run.
Existing completed stage caches are not invalidated by changing the setting;
use the cached experiment above to explicitly compare old and new cleanup.
The existing default `lock` and its settings remain available.

## Results and review

See [contact-cleanup-results.json](contact-cleanup-results.json) for the final
measurements and [the fixed-camera comparison](../experiments/out/contact_cleanup/jump/review/comparison.mp4).
Each row of the video uses the same camera for original and corrected animation;
the camera does not follow the root. The review floor is excluded from asset export.

The jump still has the same nine all-paws-airborne frames (1.875–2.25 seconds).
The lowest vertex of the entire corrected jump is 0.039% of the mesh diagonal
above the rest floor; the original cleanup reached 3.922% below it.
Its final-second mean root speed falls from 4.984% to 0.052% of mesh diagonal per
second. The last half-second of paw motion is stationary to numerical precision.
The detector starts settling at 6.792 seconds; the quarter-second blend finishes
at 7.042 seconds. That is slightly too late for a complete one-second hold in an
eight-second animation. The original one-second check is kept and still fails.
Tail motion also remains: full-mesh peak final-second speed falls from 23.279% to
9.030% of diagonal per second. Preserving it is not proof that it is all intentional;
separating actual tail motion from reconstruction jitter remains unresolved.

Continuous Walk, Run, and biped Walk are not classified as terminal stops. However,
their known-motion error increases after correction; the almost exact fox motion
is particularly sensitive. Some authored fox paw positions already lie below the
chosen rest floor (about 1.05% of the mesh diagonal in the exact-track diagnostic),
so strict floor correction and exact reconstruction conflict. This does not explain
away the whole regression: contact inference and locking also need better
confidence handling. A single rest plane and hard contact assumptions are not yet
a universally correct asset/motion contract.

Mean vertex error against known motion, as percent of mesh diagonal:

| Cached reconstruction | Before cleanup | Original cleanup | Contact cleanup |
| --- | ---: | ---: | ---: |
| Fox Walk | 2.148 | 2.089 | 2.221 |
| Fox Run | 3.903 | 3.925 | 3.973 |
| Biped Walk | 6.077 | 5.987 | 6.145 |
| Exact-track fox Walk | 0.011 | 0.201 | 0.519 |

The regression gate therefore **rejects default promotion**. The next useful work
is ground-plane calibration and contact confidence against observed motion, plus
distinguishing a planted-body stop with idle motion from a completely static hold.
Do not tune the solver repeatedly to make this one jump pass the strict validator.

## Artifact validation

The corrected GLB preserves the original mesh, materials, skeleton, and 192-frame
duration. It is reimported and compared at every pose against both Blender's first
bake and the Python skeletal result. The comparison renders include source and
opposite views at airborne, landing, and ending poses. Export correctness and
improved contact are separate from a claim of generally correct animation.

Software tests cover sole grouping, missing observations, ongoing locomotion,
takeoff/landing separation, unit scaling, preservation of the root and airborne
poses, and collision with a rotated nonsole paw surface. Exact numeric export
checks are in the result bundle and `jump/review/checks.json`.
All 42 software tests pass. GLB reimport differs by at most 0.000098% of mesh
diagonal; the Python-to-export check differs by at most 0.000160%.
