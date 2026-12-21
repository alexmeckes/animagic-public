# Salvage coupled upper-body fit

**Decision: retain the placement diagnosis; reject for animation delivery.**
Codex review, 2026-09-12; no user acceptance inferred. Moving the upper body
and treating head facing as uncertain resolves much of the placement conflict.
It does not resolve the source's whole-body support pose or qualify deformation.

## Intent and controlled trial

Same Salvage character and five-second, 24 FPS one-shot fall. This is experimental
video reconstruction using the saved SkinTokens rig, original source camera,
[neck-only candidate](salvage-neck-placement.md) and saved head-facing estimate.
Only local CPU fitting and Blender rendering ran. No new fal, SkinTokens or
remote GPU inference, camera recovery, bone scaling or skin optimization ran.

One 280-step known-observation recovery control precedes one 400-step fit;
there was no parameter sweep. Five smoothstep correction knots at frames
45, 49, 53, 57 and 64 vanish at 38 and 68. Only frames 39–67 change.
Waist, spine, clavicles, arms, neck and head can move; hip/root and legs stay
fixed. Torso/clavicle correction norms are bounded below 0.8 rad, neck below
1 rad and arms below 1.2 rad. Head global orientation can depart by up to
0.8 rad from the prior facing estimate, with a soft penalty.

The objective combines original-image head-box center/extent, saved hand-surface
trajectories, excess floor penetration, original fit landmarks, rotation priors
and temporal penalties. `protocol.json` pins inputs and numeric weights.
Its phrase "upper-limb joint labels" is narrower than the implementation:
all original fit labels in the interval except crown/nose are included.
Frozen leg labels contribute constant terms. Its "8mm" wording means 0.008
rig units; this trial does not independently establish a physical meter scale.
These are documentation qualifications, not changes to the executed solver.

## Evidence and assumptions

- Observed: original head components at 45, 49, 53, 57, 64 and original fit
  annotations. Head-box evidence measures extent/placement, not unique facing.
- Priors: original camera and body proportions, saved facing, and the baseline
  hand surfaces with fivefold preservation strength during assumed support
  frames 50–61. These hand positions are not verified source contacts.
- Unknown: hidden depth and far-side anatomy, unique head orientation and
  correct support mechanics. An alternate render is a diagnostic view, not
  an additional observed view of the source.
- Frames 8, 38, 60 and 105 stay excluded from fitting. Repeated use of these
  frames across earlier trials makes them development checks, not fresh
  held-out generalization evidence. Crown silhouette extrema are also not
  guaranteed to correspond to a fixed material crown point during a bow.

The synthetic control perturbs a known torso/arm pose and recovers its head
box and hand surfaces. Mean hand error falls from 0.06393 to 0.000235 rig units;
head-center error is 0.79 px and orientation error 6.50 degrees. This validates
local coupled recovery, not uniqueness or image-to-pose inference.

## Results

Source errors use native 1280×720 pixels. Visible-head review uses depth-rendered
masks, independently of the fitter's projected all-head-vertex bounds.

| Metric | Original curve | Previous neck-only | Coupled fit |
| --- | ---: | ---: | ---: |
| Mean fit-frame head-center error, px | 29.45 | 41.10 | 3.29 |
| Frame 53 head-center error, px | 3.81 | 40.99 | 1.58 |
| Excluded frame 60 head-center error, px | 65.96 | 110.31 | 44.00 |
| Original fit landmark mean, px | 13.31 | 14.82 | 13.83 |
| Original excluded landmark mean, px | 44.16 | 49.18 | 43.69 |
| Normalized head-structure cost | 0.2744 | 0.1731 | 0.1857 |
| Left-hand maximum penetration, rig units | 0.00347 | 0.00347 | 0.00328 |
| Right-hand maximum penetration | 0.00117 | 0.00117 | 0.00199 |
| Whole-mesh maximum penetration | 0.00879 | 0.00879 | 0.00879 |
| Neck/head edge stretch p99 | 1.480 | 1.293 | 1.339 |
| Neck/head edge stretch maximum | 2.391 | 2.416 | 2.526 |
| Head vertex acceleration maximum, rig units/s² | 21.79 | 27.71 | 18.97 |

Fit-frame placement improves 92% against neck-only and 89% against the original
curve. Frame 60 improves 60% against neck-only but retains 44 px error.
The strongest shape regression is frame 64: normalized cost rises from 0.330
to 0.394. Head orientation departs from the prior by 18.66 degrees on average
and at most 38.13 degrees in the active interval. Better center placement has
partly traded away the bowed facing rather than proving its correctness.

Mean hand-surface displacement during the active interval is 0.000924 rig units.
Worst displacements during support are 0.00475 left and 0.00319 right;
worst full-sequence displacements are 0.00919 and 0.00635. Added support slide
relative to the baseline trajectory is at most 0.00340 left and 0.00362 right.
Per-frame penetration increases by as much as 0.000586 left and 0.000818 right,
even though the aggregate worst hand penetration decreases. Aggregate extrema
alone would hide the right-hand regression. Hand acceleration maximum decreases
slightly from 26.10 to 25.91 rig units/s².

Regional strain also prevents a deformation pass: maximum right-arm edge stretch
rises from 3.310 to 3.474, and torso maximum from 2.117 to 2.265 against neck-only.
Left-arm maximum remains approximately 2.930. These regions include edges touching
the dominant-weight region, including boundary seams; they are diagnostics rather
than independent anatomical strain measurements.

Sampled source-view mesh and skeleton overlays at 53 and 60 retain the mismatch
between the source's extended support arms and the reconstructed support pose.
The mesh's hands remain tucked close to the torso. Alternate mesh views show
head and upper-body movement without resolving the inherited leg/body depth.
The frame-64 head lifts and exposes more face than the prior bowed candidate.
This is a local placement improvement, not a convincing complete fall.

## Validation and stage decisions

Root/leg local rotations and joint positions are exactly unchanged. Vertices
with no upper-body influence are unchanged; outside frames 39–67, differences
are at floating-point precision. Bone-length error is below 1.4e-16 rig units.
Blender pose heads agree with saved FK within 1.47e-7 rig units. Full-mesh
floor checks, per-hand drift, regional edge stretch and vertex acceleration
are saved alongside finite/proper-rotation and video-integrity validation.

| Stage | Decision | Evidence / limitation |
| --- | --- | --- |
| Intent and rig | needs_review | Existing SkinTokens rig reused; no fresh rig qualification |
| Source and visibility | needs_review | Original observations reused; depth remains inferred |
| Whole-body motion | rejected | Sampled skeleton/mesh preserve support and depth mismatch |
| Contacts and temporal behavior | needs_review | Quantified drift/penetration; support correctness unverified |
| Deformation | rejected | Worst neck/head strain worsens; challenge poses not run |
| One-shot ending | not_checked | Ending unchanged; no new boundary qualification |
| Export and engine playback | not_checked | Diagnostic NPZ and renders only |

Reviewer: Codex, 2026-09-12. Visual review used sampled phase sheets and skeleton
overlays; normal and slow videos were fully decoded for integrity, not watched
continuously. This result neither overrides prior user rejections nor promotes
a solver default. Known-motion holdouts and saved-case regressions remain needed
before generalization claims. Source evidence preparation still includes manual
observations; the experiment is not an automatic detector.

## Artifacts and reproduction

Outputs: [`experiments/out/salvage_upper_body_fit`](../../experiments/out/salvage_upper_body_fit).

- [Four-panel comparison](../../experiments/out/salvage_upper_body_fit/comparison.mp4),
  [slow comparison](../../experiments/out/salvage_upper_body_fit/comparison-slow.mp4),
  [alternate view](../../experiments/out/salvage_upper_body_fit/other-view.mp4).
- [Mesh phases](../../experiments/out/salvage_upper_body_fit/mesh-phases.jpg),
  [skeleton overlay](../../experiments/out/salvage_upper_body_fit/skeleton-overlay.jpg),
  `coupled.npz`, full-mesh caches, control, protocol, optimization logs,
  `metrics.json`, `independent-audit.json`, `render-audit.json`, `validation.json`.
- `review-hashes.json` binds exact report, inputs, scripts and reviewed artifacts;
  `workflow-review.md` records the delivery decision.

From the repo root, the saved candidate can be independently audited with
`.venv/bin/python experiments/review_salvage_upper_body_fit.py audit` and
`.venv/bin/python experiments/audit_salvage_upper_body_fit.py`.
`render_salvage_upper_body_fit.py` runs in background Blender;
`review_salvage_upper_body_fit.py package` packages those frames.
The fit script's `prepare` then `run` entrypoints initialize a fresh experiment;
do not overwrite the frozen evidence to retry it.

The next substantive hypothesis should recover whole-body support and observed
hand placement together, with uncertainty for hidden depth. Keeping an incorrect
hand trajectory stable limits the body pose around it. Preserve per-hand and
facing regressions, and reassess the whole pose before another regional patch.
