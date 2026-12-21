# Salvage fall: using H3 hand regions in an arm fit

**2026-09-12 — executed on the character mesh; reject this fit for delivery.**
Adding the generated view improves its own hand-region objective and reduces
hand penetration, but worsens original-source agreement versus the matched
source-only fit. The broader head/body orientation mismatch remains.

## Trial

This follows the [landing framing/correspondence test](salvage-h3-landing-margin.md)
on the **video-driven reconstruction** path. The user requested trying the next
fit. The existing continuous-curve fall, SkinTokens rig, binding, original source
and padded H3 output were reused. No new fal generation, rigging or GPU inference
ran; local CPU fitting and Blender diagnostic rendering ran.

Two actual fits start from identical saved motion:

- **Source-only:** projected hand surfaces fit the two blue hand regions in
  original landing frame 53, with the original fit-split arm labels, a pose
  prior, hand penetration and smoothness penalties.
- **H3:** the same fit additionally uses the two generated hand regions from
  the padded orbit's final frame, with relative weight 0.35.

These target regions are pixel clouds, not the rejected tracked-dot estimates of
wrist/elbow centers. Both fits adjust only six upperarm/forearm/hand local
rotations. A bounded correction is smoothly applied over source frames 38–68,
peaking at 53 and zero outside. Root, torso, head, legs and skin are fixed. This
isolates the arm intervention, but cannot repair whole-body orientation.

The H3 view uses an **inferred weak-perspective normalization**: nominal −45°
world-up orientation, with scale/offset fitted to the frozen baseline head and
generated cyan head extent. It is not a calibrated camera. Scale is 625.77
pixels per rig unit. Head extent cannot resolve orientation, and the baseline
head itself is wrong at landing. These are material limitations, not measured
extrinsics. The normalization is frozen before the source-only/H3 comparison.

Budget: two synthetic controls plus two actual fits, each exactly 240 Adam steps;
no sweep, retry or shared-default promotion. Inputs and solver are hashed in
`experiments/out/salvage_h3_region_fit/protocol.json`.

## Known-camera control

Exact projected hand-vertex clouds from the saved `prone_reach` pose test the
region objective with correct geometry/camera and perturbed arm rotations. The
additional calibrated view reduces mean arm-joint error from 0.00474 to 0.00108
rig units and mean hand-surface error from 0.00873 to 0.00117. This supports the
numerical method under correct input assumptions; it does not validate H3's
geometry or its inferred camera on the fall.

## Actual fall results

| Metric | Previous curve fit | Source-only correction | H3 + source correction |
| --- | ---: | ---: | ---: |
| Mean held-out original-source error | 44.16 px | 44.02 px | **45.69 px** |
| Mean arm error at held-out source frame 60 | 46.49 px | 45.69 px | **55.47 px** |
| Near-arm held-out mean | 39.63 px | 39.89 px | **43.74 px** |
| Far-arm held-out mean | 53.34 px | 52.12 px | 52.97 px |
| Maximum hand penetration | 0.00347 | 0.00638 | **0.00178** |
| Maximum full-mesh penetration | 0.00879 | 0.00879 | 0.00879 |
| Arm-edge length ratio, 99th percentile | 1.524 | 1.526 | **1.579** |
| Maximum hand-vertex acceleration | 26.10 | 27.74 | **28.13** |

Penetration is in rig units and acceleration in rig units/s². Arm-edge ratios
are relative to rest lengths over the changed interval; they are deformation
diagnostics, not a newly approved skin-quality threshold. The H3 fit's maximum
edge ratio is slightly lower, while its 99th percentile is worse; retain both
in `metrics.json`.

The aggregate held-out source error worsens about 3.8% versus source-only; the
changed arm labels at frame 60 worsen about 21.4%. These previously used labels
are development regressions, not a fresh independent generalization set. The
unchanged earlier/later frames dilute the aggregate difference.

Visual inspection of source and alternate mesh views shows different arm/hand
placement, but no convincing correction of the fall as a whole. At frame 53 the
mesh head/body orientation differs from the source. A head-based normalization
of a fixed incorrect pose cannot establish reliable camera geometry. The
projection overlay also shows source and H3 hand targets that the restricted fit
does not satisfy together. This trial does not isolate whether disagreement is
caused by camera assumptions, inferred geometry, source correspondence, binding
or the restricted arm parameterization.

## Verification and review

Reviewer: Codex, agent, 2026-09-12. Inspected mesh phase comparisons at 45, 53, 60
and 68, alternate views at 53/60 and projection overlays. Normal/slow videos are
diagnostic artifacts; continuous playback and target-engine review are not
claimed. No explicit user acceptance of the resulting animation is inferred.

- Proper rotations verified. Non-arm local rotations and root trajectories
  remain exactly unchanged. Positions outside the correction interval also
  remain exactly unchanged.
- Blender bone heads match fitted arrays within 8.20e-8 rig units. Original
  materials and binding are reused. The 91 unchanged frames per variant/view
  reuse the corresponding baseline renders; 29 changed frames are rerendered.
- No skin optimization, GLB/BVH delivery export, subframe engine playback or
  deformation qualification ran. The imposed existing ending is unchanged.

Artifacts under `experiments/out/salvage_h3_region_fit/`:

- `comparison.mp4` and `comparison-slow.mp4`: source, previous curve fit,
  source-only correction and H3 correction, labeled in a four-panel comparison.
- `other-view.mp4`, `alternate-phases.jpg`: source-only/H3 alternate mesh view.
- `projection-overlay.jpg`: each fit's hand surfaces against original/H3 images.
- `source_only.npz`, `h3.npz`: full diagnostic sequences, with correction values
  and temporal envelope; all untouched motion is retained.
- `controls.json`, `metrics.json`, `inferred-camera.json`, optimization logs,
  `render-audit.json`, `review-hashes.json`: numerical results and provenance.

H3 motion SHA256:
`dc31f75fbadd780d70c089cb24724db411fa1aa035b3bf8207ddf30610e39ce2`.
Comparison SHA256:
`6ff447a09d9053b79c03be4e95fee20babd7028fdb391c765fde06d3f3e479a7`.

**Technical:** fits, numerical control and diagnostic mesh rendering completed.
**Visual/action:** rejected for delivery because source fidelity and some
deformation/smoothness measures regress, with the body/head mismatch unresolved.
**Source/camera evidence:** needs review; novel geometry is inferred.
**Rig/skin qualification, final export, engine and generalization:** not checked
by this trial. Prior rejected motion reviews remain controlling.

## Next hypothesis

Test camera and whole-body orientation jointly, using explicit uncertainty and
known-camera controls. Fit the body/head evidence before making arm projections
depend on it, and preserve original-source agreement as an independent check.
A useful generated view does not become reliable 3D evidence merely because a
surface objective can be minimized against it. Do not regenerate H3 views or
increase their weight to conceal this disagreement.

Local reproduction uses the saved request outputs; no external generation is
needed. The fit's `run` stage guards against overwriting a completed trial.
Rebuilding changed artifacts requires refreshing their hash-bound review.
