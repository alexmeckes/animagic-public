# Dog SkinTokens rig calibration

2026-09-18. **Retain a modest static-binding improvement; reject the hop refit as
a complete repair.** Same SkinTokens rig throughout. No replacement skeleton,
new video, GPU job, ActionMesh inference, SkinTokens inference or TypeSafe call.

## Intent, evidence and scope

This is character preparation for the existing novel-motion AI-video path. The
source is the same beagle turning hop. Its five difficult samples (frames 15–19,
6fps, 2.50–3.17 seconds) remain a diagnostic excerpt, not a complete action or
loop. The original 31-bone hierarchy, joint positions, rest frames, mesh and
textures are immutable. The baseline already includes the earlier wrong-leg
paw-binding repair; this test does not claim that repair as a new result.

The proposed stage is [SkinTokens rig calibration](../skintokens-rig-calibration.md),
after binding/transfer and before fitting motion. This first implementation
optimizes static weights only. It does not qualify or optimize anatomical pivots
and limits. The rest-chain bend-plane normals at elbows, knees and hocks are
within approximately 3–8 degrees of the current X bending axis; this consistency
check does not establish anatomical truth or justify moving joints. Existing
case-specific motion bounds remain unvalidated.

Anatomy and regions are explicit dog-specific priors: X bilateral, -Y forward,
Z up; four named chains and fixed geometric paw/collar/belly masks. The original
agent-applied hop landmarks remain uncertain fit evidence, with invisible points
excluded. No new automatic observation claim is made.

## Controlled calibration

`experiments/calibrate_dog_skintokens.py` freezes its protocol before solving.
Twelve synthetic bends supply calibration poses: paired proximal/distal bends,
torso bends and coupled flexion/extension. The objective transports rest edges
through the closest proper rotation of the baseline blended transform, seeking
less stretching with bounded displacement and weight changes. A single LBFGS
budget of 100 iterations/125 evaluations ran (104 loss evaluations, about 5.3s).
No target hop motion or observations enter this optimization.

Each vertex retains its original nonzero influences, at most four; a convex
mixture limits each weight change to .25 (actual maximum .1633). Coincident seam
copies share parameters. The neutral surface, all bones and 11,760 protected
vertices remain unchanged within the stated numerical bounds. Head, ears, tail
and the rest of the excluded surface are protected. There are no pose-dependent
weights, new influences, morphs or per-frame corrections.

Forty reserved poses include neutral, isolated bends at different angles, splay,
crouch, extension and asymmetric landing. These are mechanical stress tests,
not independently verified canine action poses. Every region/pose is measured;
six named challenge poses are rendered before/after from both sides using the
actual original armature. Baseline and candidate Blender skin agree with numerical
evaluation within 1e-5 units. Visual changes are modest; distorted joints are not
universally fixed.

## Results

Average regional p95 absolute log-edge-strain across reserved probes improves
**15.3%**. The surface displacement p95 is **0.101% of model height**; maximum
displacement is **2.37%**. Neutral error is 7.32e-8; protected motion is exact.
Every probe's regional p95 stays within the declared baseline×1.10+.01 allowance.
Small regressions remain, including a hind-left collar increase of .0306 on one
pose; this comparison allowance is not an absolute deformation-quality gate.

| Region, worst reserved pose | Baseline p95 strain | Calibrated |
| --- | ---: | ---: |
| Whole mesh | .251 | .220 |
| Belly | .513 | .417 |
| Front-left paw | .297 | .252 |
| Front-right paw | .298 | .237 |
| Hind-left paw | .301 | .241 |
| Hind-right paw | .341 | .282 |

With motion exactly frozen, the same regional comparison allowance passes on
the saved trot, hurdle jump and turning hop. Whole-mesh worst p95 strain changes
from .237 to .216, .427 to .392, and .433 to .407 respectively. The hop's hind-left
collar worsens from .736 to .790 despite other improvements. These are saved-case
regressions on one character, not known-motion ground truth or generalization.

The calibrated rig is then frozen and the original two-stage hop fitting policy
is replayed: 120 body iterations + 320 joint iterations, then the same 320-iteration
orientation correction. Observations, estimated camera, bounds, objectives and
budgets are fixed. The first pass's source p95 error changes from 38.96 to 38.84px.
The orientation refit instead regresses from **45.05 to 49.17px**, failing the
predeclared +2px allowance. Front-left paw strain also fails at frame 18
(.137 → .172). Final front-left sole-axis tilt worsens from 65.8° to 69.6°.

At frame 19, belly edges stretched over 2× rest length fall from 3.31% to 1.68%,
and hind-left paw edges over 2× fall from 1.82% to zero. However, hind-left collar
collapsed triangles rise from .666% to .909%. These local regressions prevent
calling the result a clean deformation fix. Visual review of all five native
poses in source/opposite views and the full-size landing agrees: less stretching
in places, but the same over-compressed landing and awkward paw orientation.

## Export, presentation and decisions

The reusable neutral `calibrated-rig.glb` retains one skin, 31 bones, no animation
and no morphs. Its Blender reimport verifies rest geometry and calibrated weights.
This caught Blender's hard-coded 1e-4 influence cutoff: the first neutral export
lost weights up to 9.90e-5 and failed exact-binding validation. That exporter output
is preserved. A serialization step restores only the calibrated joint/weight
buffer entries after checking position matches and identical weights among nearby
seam copies. The corrected neutral export reimports with exact weights and
2.42e-7 maximum rest-position error. The animated diagnostic retains the original
exporter's small-weight pruning; its measured skin parity below includes that loss.
The separate hop GLB has one skin, 31 bones, one 2/3-second action and no morphs,
with exact original texture pixels. The bones are displayed from that actual
export in the separately labeled X-ray comparison.

Native Blender skin error is 2.31e-7. Export baking is 192fps, retaining five
observed poses rather than inventing motion observations. Blender reimport at 41
timestamps/60fps has maximum error 3.85e-5; Godot 4.7's independent headless bone
evaluation with imported binds has maximum skin error **4.45e-5**, below 1e-4.
Both include time zero, native keys and intervening times. Godot is numeric
headless evidence, not rendered engine playback, contact or gameplay qualification.

Comparisons show AI video / prior actual rigged mesh / calibrated actual rigged
mesh after refit. Source-camera geometry is fixed; opposing/quarter views use
the existing automatic framing policy. Native 6fps and 3× slow MP4s are packaged;
slow GIFs repeat for inspection, without a seamless-loop claim. Ordered native
frames were visually reviewed, not independently watched as real-time playback.

| Stage | Decision |
| --- | --- |
| Existing SkinTokens skeleton/mesh preservation | Accepted technical invariant |
| Independent weight-calibration comparison | Relative probe gates pass; retain candidate |
| Anatomical joint placement/limits qualification | Not established; unchanged |
| Same-policy hop refit | Rejected: source and front-paw regression |
| Complete skin quality | Rejected: remaining local distortion/collapse |
| Export and numeric Blender/Godot parity | Accepted technical checks |
| Contacts, full action/loop, rendered engine playback | Not checked |
| User acceptance/generalization | Not established |

Artifacts: `experiments/out/dog_skintokens_calibration/`. The hash-bound
`workflow-review.json` preserves these separate decisions. Original baselines
remain unchanged. Early orchestration failures (one incorrect saved-motion path
and a Blender import of unavailable SciPy) are retained as logs; fixes changed
execution plumbing, not the hypothesis or optimizer settings.

The next investigation should isolate feasible crouch/landing joint poses on
this same SkinTokens skeleton and test the fitter against known projected poses.
Keep this binding candidate frozen. Neither further weight stiffening nor an
unchanged GPU rerun addresses the remaining pose-fit failure.
