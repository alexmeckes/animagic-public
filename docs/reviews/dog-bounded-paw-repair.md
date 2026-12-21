# Dog jump: firmer paws with bounded front-leg motion

2026-09-16. Implemented and tested the requested paired skin/motion repair.
**Partial improvement; rejected as a complete repair.** The original jump and both
previous rejected trials remain unchanged. No GPU or video generation ran.

## Controlled sequence

The first new skin assigned the distal front paw to its existing wrist bone below
Z.06, blending back to the original skin byZ.10. This made paw blocks rigid but
worsened independent collar strain: left .118 to .293, right .113 to .261. The
rigid boundary extended above the wrist pivots at approximatelyZ.039. That trial
is preserved in `firm_paws/` and was not fitted or promoted.

The new evidence motivated a geometric change: put the rigid boundary at each
actual wrist head and blend to original weights halfway up the forearm. Preserve
all mesh geometry, the31-bone skeleton and non-front weights; at most four active
influences remain. This `articulated_paws/` binding improves the collar test to
.151/.145, but still narrowly misses the unchanged limits .150/.144. Its73-pose
broad qualification therefore **fails**. Four independent90-degree sagittal wrist
probe pairs were rendered and reviewed. They exceed the later70-degree motion
limit; this scope difference does not erase their failure.

A single bounded diagnostic fit then completes the requested paired test. It is
not admission of the binding as generally qualified. Skin stays frozen. Only six
front-leg joints change, with these rest-axis XYZ bounds in degrees:

| Joint | X flexion | Y and Z |
| --- | --- | --- |
| Shoulder | -90 to50 | +/-30 |
| Elbow | -110 to20 | +/-15 |
| Wrist | -70 to70 | +/-15 |

These are explicit experimental priors for this rig, not measured canine joint
limits. The fit uses rigid approximations of dense paw patches and20x distal
sample weight, the existing3000 samples and220-iteration budget. Root motion,
toes, hind legs and other joint angles are exact. No smoothing or ground locking
was introduced.16,541 vertices outside front-leg support remain exact.

## Results and remaining failures

| Measurement | Original jump | Bounded candidate |
| --- | ---: | ---: |
| Left/right crouch paw pitch, frame8 | 74.7 /82.0 degrees | 45.3 /48.2 degrees |
| Left/right p95 orientation error to dense patch | 68.8 /78.5 degrees | 36.1 /41.1 degrees |
| Left/right p95 paw-center error / height | 3.00 /3.74% | 1.07 /1.69% |
| Left/right full-paw p95 edge log-strain | .1035 /.0844 | .1000 /.1048 |
| Whole surface p95 error / height | 5.36% | 5.30% |
| Whole surface maximum error / height | 16.69% | 17.40% |

The distal core belowZ.035 is rigid by construction and evaluated accordingly.
However, the wrist transition Z.035–.10 worsens: left p95 strain .180 to .432,
right .155 to .408. Do not use the rigid-core result to hide that displacement
of deformation. The right full-paw strain also exceeds its comparison gate.
Center/range/opening gates pass, but global surface and deformation gates fail.

The previous trot was evaluated with frozen motion under the candidate skin.
Its right-front center error slightly worsens from2.876% to2.973% of height;
left-front is3.093% versus3.061%. The original trot asset was not modified. These
are compatibility diagnostics, not a new trot acceptance.

Codex reviewed all31 native candidate poses in both three-quarter views, source/
before/after packaged frames32 and48, and four independent wrist-probe pairs.
The paw blocks are more coherent and the crouch curl is reduced, but flight
wrists remain compressed/bulged and the source's flat crouch paws are not recovered.
Missing vertical jump travel remains; root was fixed in this repair.

## Delivery and reproduction

The comparison columns are source / previous rig / bounded candidate, with two
output views. Output cameras match the prior preview. Actual skeletal GLB playback
was rendered at24fps; all121 samples are finite and31 native keys match the
export reference within1e-4units. Native reimport passes. The output has one skin,
31bones, no morph targets, original rest mesh and exact original texture pixels.
This does not establish contact, triangle clearance, loop or engine qualification.

Artifacts: `experiments/out/dog_actionmesh_jump/articulated_paws/fit/`
contains `comparison.gif`, `comparison.mp4`, `dog-skintokens-jump.glb`, `.blend`,
`comparison-metrics.json`, `region-detail.json` and hash-bound `workflow-review.json`.
The original assets and unsuccessful trials remain preserved separately.

Scripts: `repair_dog_firm_paws.py` preserves the first failure;
`repair_dog_articulated_paws.py` applies the pivot-based change;
`fit_dog_bounded_paws.py` performs the single bounded fit;
`render_dog_bounded_paws.py`, `validate_dog_bounded_paws.py`,
`render_dog_bounded_paw_preview.py`, `package_dog_bounded_paws.py`,
`audit_dog_bounded_paws.py`, and `finalize_dog_bounded_paws.py` build the evidence.
Completed numerical candidates refuse silent overwriting.

Next evidence should isolate wrist pivot/transition geometry and deformation
under a fixed desired paw orientation. The experiments establish a tradeoff;
they do not yet establish that changing topology or joint placement is the unique
solution. Do not keep stiffening weights or repeatedly increasing fitting weights.
