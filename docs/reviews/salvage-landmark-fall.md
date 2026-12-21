# Salvage fall: checked landmarks and whole-sequence fitting

**Rejected for delivery.** Checked image landmarks and contact intervals improve
hand height and annotated-pose alignment, but this solver still produces body and
head excursions between those poses. Its improved median error conceals an impact
regression, worse maximum error and an unsettled ending.

## Intent, provenance and bounded hypothesis

Novel-motion video reconstruction on the same Salvage deckhand and the same
five-second natural AI fall. Intended playback is a one-shot that finishes prone
and settled. The conditioned SkinTokens GLB, all weights, rest lengths, source
video and saved MoCapAnything predictions remain fixed. The minimum-swing decoded
motion from the integrated route is the immutable baseline.

This trial ran local CPU float64 optimization and Blender diagnostics/export.
It did **not** run another GPU prediction, SkinTokens job, video generator or
automatic anatomical detector. Landmarks and contact timing were checked manually
by the Codex agent. This is a diagnostic of better observations, not an automated
workflow success.

`experiments/out/salvage_landmark_fall/protocol.json` freezes source, camera, rig,
baseline, raw-prediction, annotation and solver hashes before fitting. The bounded
bundle is native-frame image observations, freely recovered root travel,
fixed-length skeletal FK, soft saved-rotation/depth priors, whole-sequence temporal
penalties, inferred surface support and floor nonpenetration. One fixed 500-step
Adam fit ran; no parameter sweep or second fit was performed. Local optimization
took approximately 3.4 seconds, excluding preparation, review and export.

The baseline is resampled from the actual selected source indices
`floor(i * 120 / 64)` onto 120 frames at 24 FPS, using local-rotation SLERP. Its last
prediction corresponds to source frame 118; frame 119 holds that prediction before
the fit. Original baseline bytes are unchanged. Both comparison variants use this
same timeline.

## Evidence, inference and unknowns

| Region | Evidence used | Assumptions and missing coverage |
| --- | --- | --- |
| Near arm/leg | Visible clothing boundaries, wrist/ankle estimates, hand/toe surface proxies | Bone centers beneath clothing are inferred, with broad uncertainty radii; proportions in generated images need not match the rigid rig. |
| Far arm | Visible wrist/hand estimates during reaching and landing; occasional elbow estimates | Near/far identity follows the original camera convention. Hidden shoulders and early hidden hands are omitted. |
| Far leg | No checked targets | Its pose/depth remain dependent on the saved prior. Missing observations never become zero-error targets. |
| Head | Crown and visible nose surface proxies | The nose is omitted at impact because identity is unclear. Sparse points do not fully determine head orientation. |
| Support | Two approximate hand-contact intervals, source frames 50–61 and 74–119, plus short near-foot intervals | Floor is the lowest rest vertex. The intervening hand lift is unconstrained. Contact timing was reviewed across the source, including the held-out time region. Torso support and palm normals were not measured. |
| Camera/depth | Original 1280×720 `side_high` render camera and full video frames | Continued calibration through the generated clip is assumed. The 576×576 processed-input camera is not used for these native coordinates. Alternate review views are projections of the reconstruction, not additional video evidence. |

There are 88 point observations at fit frames **0, 15, 30, 45, 53, 68, 90, 118**.
There are 41 held-out point observations at frames **8, 38, 60, 105**. Only fit
labels enter the loss. The holdout tests pixel prediction at unused times; it is
neither independent 3D truth nor a holdout of contact timing.

Joint estimates use 28-pixel radii at native resolution; visible surface proxies
use 14–18 pixels. Hand/toe proxies use exact averages of their frozen LBS regions;
crown/nose patches are recorded explicitly. These correspondences remain
approximate. Contact penalties use moving mesh vertices, including rotational
motion, rather than putting wrist/ankle joints on the floor. No skin-strain term
was used to suppress the intended action.

## Results and regressions

| Measurement | Resampled baseline | Candidate |
| --- | ---: | ---: |
| Fit-label median error, native pixels | 86.59 | 2.93 |
| Held-out median error, native pixels | 85.29 | 48.03 |
| Held-out mean error, native pixels | 84.58 | 81.91 |
| Held-out maximum error, native pixels | 160.37 | 276.95 |
| Held-out impact frame 60 median error, pixels | 103.0 | 123.9 |
| Maximum full-mesh floor penetration, rig units | 0.05316 | 0.00157 |
| Joint acceleration p95, rig units/s² | 11.21 | 18.33 |
| Joint acceleration maximum, rig units/s² | 165.09 | 89.23 |
| Final-second vertex speed p95, rig units/s | 0.1656 | 1.1976 |
| Near-arm edge-strain p95, relative to rest | 14.36% | 23.51% |
| Far-leg edge-strain p95, relative to rest | 26.42% | 28.69% |

The frozen median-pixel criterion (at least 20% improvement) is met at **43.7%**,
but the mean improves only 3.2%. That is not sufficient for acceptance. Both hands
reach the floor, with mean absolute contact-height residual below 0.0001 rig units
in the checked hand intervals; material-point sliding remains. Bone-length error
stays below 2.3e-16 rig units in both variants. The rig's rest height is about
0.854 units; no physical meter scale is asserted.

All regional errors, per-point residuals, contact intervals, surface sliding,
strain and worst errors are retained in `metrics.json`. The unchanged binding
does not become qualified because the motion meets a contact objective. Increased
motion distortion also changes its deformation errors.

Agent visual review found persistent initial arm spread from the alternate view,
an implausible body turn during landing, and a deep head/body dip between the
similar annotated ending poses. The dense ending strip makes the latter visible.
This experiment exposes a motion-recovery failure upstream of skinning; it does
not establish that the existing skin or joint placement is otherwise sound.

The first alternate-camera renders clipped the reaching hands. Those images and
their audit are retained with `_clipped` names. A fixed 33 mm review lens, selected
from the complete vertex bounds of both variants, includes the whole character
throughout the final alternate-view comparison. Source-view calibration and motion
were unchanged. This was a review-framing correction, not another fit.

## Validation and decisions

Known controls pass for projection, translated-root recovery, FK, frozen LBS and
rotation gradients. They establish implementation behavior, not recoverability
of hidden motion. Candidate BVH joints roundtrip within 2.33e-6 rig units. The
NumPy frozen-skin surface agrees with the actual Blender bake within 1.39e-6 units.
The exported GLB is reimported and compared by ordered triangle corners; its exact
maximum error and hashes are in `validation.json`.

Normal and one-third-speed source/mesh and both-view comparisons contain all 120
frames and decode at 24 and 8 FPS, respectively. Source grids, annotated impact,
skeleton phases, actual-material mesh phases and the dense ending strip were
inspected by the Codex agent. Continuous playback and target-engine playback were
not observed; generated videos are available for that review.

| Stage | Decision, Codex agent / 2026-09-12 |
| --- | --- |
| Immutable-input and numerical implementation checks | accepted technically |
| Skeleton/action | rejected: landing twist and between-keyframe excursions |
| Contacts | needs_review: height improves; slip and body support remain unresolved |
| Deformation | rejected for delivery; frozen unqualified binding, regional regressions |
| One-shot ending | rejected; shared settling check fails |
| Surface export roundtrip | accepted technically; separate rig correspondence still fails after seam splitting |
| Target engine / independent 3D recovery / generalization | not_checked |

The shared export checks retain penetration, acceleration, ending and
rig-correspondence failures. `summary.json` therefore has `status: rejected`,
an empty `export`, and a diagnostic GLB in `candidate_export`. `review.json`
binds these decisions to artifact hashes. No user acceptance is inferred, and
the previous integrated candidate's rejection remains unchanged.

## Reproduction and next hypothesis

Scripts:

- `experiments/salvage_landmark_fall.py`: frozen annotation preparation, controls,
  single fit and source/skeleton metrics.
- `experiments/render_salvage_landmark_fall.py`: original GLB binding/materials,
  fixed source and alternate cameras.
- `experiments/review_salvage_landmark_fall.py`: source-frame extraction,
  comparison packaging and read-only numerical audit.

The existing trial refuses to overwrite its protocol or fitted candidate. Preserve
the complete output directory before an intentional full reproduction. Existing
results can be audited without fitting:

```sh
.venv/bin/python experiments/review_salvage_landmark_fall.py audit
```

For a clean reproduction, extract `frames`, run the main script's `prepare`,
`controls`, `fit` and `review` stages, render the mesh, use the shared skeletal
export and `check_export` helpers, then `package` and `audit`. Source, rig and saved
baseline paths remain explicit local prerequisites.

The next changed hypothesis should test **temporally shared pose/root curves and
explicit torso-support/orientation evidence**, first on known target motion with
the same sparse visibility mask. The present solver has independent per-frame
variables and soft temporal penalties; it has not demonstrated coherent recovery
between observations. More keyframes or stronger smoothing alone would not prove
hidden-depth or contact correctness. Keep worst-frame/region errors and ending
behavior in the acceptance criteria. Do not repeat GPU inference or promote this
experiment into shared defaults based on its improved median.
