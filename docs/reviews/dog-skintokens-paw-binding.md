# Dog SkinTokens paw binding repair

2026-09-16. Targeted paw-shape repair retained; whole-animation fidelity gates
still fail. The original SkinTokens skeleton, dense reference and failed first
skeletal fit remain preserved. No GPU, SkinTokens generation or video inference
ran during this repair.

Diagnosis found an anatomically unrelated influence in the exported binding:
right-front paw vertices averaged 5.47% weight on the right hind-toe branch,
with up to 33.36% on individual vertices and 12 vertices dominated by that bone.
Local fitted paw rotations were moderate rather than extreme. Isolating a hind
leg rotation moved the front paw by up to 0.07868 normalized model units. This
establishes a binding defect in the saved SkinTokens transfer output; it does not
by itself identify whether inference or the upstream surface-transfer stage
introduced the assignments.

The weight-only test infers four distal limb branches from the generated skeleton
using the known dog axes and four low endpoints. Distal vertices keep only their
own branch and trunk ancestors. Remaining existing weights are renormalized,
with full correction below Z=.08 and a smooth taper to zero at Z=.15. No new
influences, geometry changes or replacement bones are introduced. This rule is
specific to the reviewed quadruped anatomy, not an arbitrary-animal default.

With exactly frozen joint motion:

- Affected paw p95 edge log-strain drops from 0.76535 to 0.07639 (90.0%).
- Unrelated-leg challenge response falls from 0.07868 to 8.04e-9 units.
- All 18,999 vertices outside the corrected set move exactly as before.
- Neutral plus 48 independent limb-root/paw rotations were evaluated. Collar
  deformation remains within the declared probe bounds; four poses were rendered.
- The paw's path worsens: center p95 error increases from 2.728% to 4.140% of
  model height. This first test **fails the trajectory gate** and is preserved.

That new evidence motivates one follow-up: refit the same generated skeleton with
the corrected static weights, using exactly the original 3,000-sample,
220-iteration optimizer policy. No further weight tuning or motion smoothing.
The refit restores much of the path while preserving the shape repair:

- Affected paw strain: **0.08947**, an **88.31% reduction** from the initial fit.
- Right-front center p95 error: **2.876%** of height, versus 2.728% initially and
  4.140% in the frozen-motion repair. The small regression versus initial is kept.
- Paw stride ranges: **96.08–101.05%** of the dense reference.
- Global surface p95 error: **3.258%** versus 3.302% initially. RMS slightly
  worsens from 1.599% to 1.605%; do not report every fidelity metric as improved.
- Front-left center p95: **3.061%**, still above the 3% gate. Whole surface and
  paw-center gates still fail; stride/opening gates pass.

Codex inspected all 31 native refit frames from both front-three-quarter sides,
a full-size frame-10 comparison, and four independent challenge-pose pairs.
The crumpled right-front paw is visibly more coherent. Other foot orientations,
source matching, contact and loop quality remain unqualified. The evidence is
frame-sequence review rather than independent real-time or game-engine playback.

The skeleton and rest asset arrays match exactly; only skin weights differ in
the binding. Final export retains one skin, 31 joints, one animation, zero morph
targets and exact original texture pixels. Actual Blender skin matches the local
fit within 3.07e-7 units. All 31 native GLB reimport timestamps pass the 1e-4
threshold (maximum 1.40e-5). This does not waive the whole-fidelity failures.

Artifacts: `experiments/out/dog_actionmesh/skintokens/paw_binding/` preserves the
weight-only trial, frozen regions, 49 challenge poses and baseline motion.
Its `refit/` contains `comparison.gif`, `comparison.mp4`, skeletal
`dog-skintokens-trot.glb` / `.blend`, and the hash-bound `workflow-review.json`.
The comparison shows initial generated binding left, corrected skin/refit right.

Workflow learning: inspect anatomically unrelated distal-limb influences and run
isolated limb-rotation probes **after binding/transfer and before motion fitting**.
First freeze motion to establish the skin defect; if a correction changes the
path, preserve that result and refit once against the same dense motion. Keep
local shape gains separate from source fidelity, contact and whole-rig approval.
No universal solver default or user acceptance is inferred from this case.
