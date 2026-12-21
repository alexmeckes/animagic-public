# Correcting hinge constraints — September 9, 2026

The second refinement pass penalized joints which were supposed to be unconstrained.
Fixing that mismatch improves the recovered fox motion on both cached ground-truth clips.
The change preserves existing geometry, materials, scale, export formats, iteration counts,
and configured weights. It does not enable the experimental observation mask.

## Cause and change

`hinge_axes_from_motion` returns a zero axis for a joint whose movement is too small or not
clearly confined to one axis. The loss computed `rotation - projection_onto_axis` for every
joint. For a zero axis, that expression is the entire rotation, so an unclassified joint was
pulled back toward rest instead of left unconstrained.

Both IK implementations now mask the hinge penalty to nonzero axes. The mean still includes
all joints, preserving the prior weighting scale for constrained joints. A regression test
demonstrated the old mismatch before the fix, then passed after it: all-zero axes now give
the same pose as no hinge constraint. The test covers both solvers. It also exposed a stale
legacy multi-view path referring to undeclared hinge parameters; its optional arguments and
tensor construction are now repaired.

## Ablation

Each candidate uses identical cached tracks and 300 solver iterations. All candidates receive
120 cleanup iterations. The baseline script was started before the fix and retained the old
loaded implementation for its complete run. Corrected cases were run in a new process.

| Variant, before correction | Walk after cleanup | Run after cleanup |
|---|---:|---:|
| First solve only | 2.332% | 3.902% |
| Same objective, fresh restart | 2.332% | 3.902% |
| Reweighting only | 2.098% | 3.929% |
| Hinge constraint only | 2.406% | 4.626% |
| Both, original default | 2.165% | 4.563% |
| Continue first solve | 2.342% | 3.872% |
| Both, initialized from first solve | 2.176% | 4.562% |

Values are vertex error relative to the original animated mesh, normalized by its bounding-box
diagonal. This isolates the main Run regression to the hinge term rather than initialization.

| Metric | Walk previous | Walk corrected | Run previous | Run corrected |
|---|---:|---:|---:|---:|
| Vertex error after cleanup | 2.165% | 2.118% | 4.563% | 3.914% |
| Mean bone rotation error | 12.83° | 12.39° | 21.75° | 19.61° |
| Unseen front-view vertex projection error | 3.815% | 3.812% | 8.245% | 7.186% |
| Unseen three-quarter projection error | 3.469% | 3.380% | 7.303% | 6.226% |
| Inferred planted-foot slide per frame | 0.127% | 0.136% | 0.053% | 0.066% |

Projection errors use character pixel height; slide uses mesh diagonal. The Run vertex error
improves by 14.2% relative to the original default. Foot slide slightly worsens on the two
ground-truth clips, so this is not an improvement on every metric. Left/right correlations
retain alternating Walk and bounding Run motion; detailed phase values are in the JSON.

The experiment matches `validate.py`: cleanup learns hinge axes from the most recent solve.
The production pipeline instead retains the first-pass axes. That path was checked separately
on the cached generated clip below. This pre-existing distinction has not been changed.

## Generated clip transfer check

The latest eight-second Omni fox clip was solved again locally from the same cached tracks,
using the production sequence and first-pass axes during cleanup. Inferred planted-foot slide
changes from 0.0389% to 0.0346% of diagonal per frame; inferred travel changes from 2.619 to
2.540 diagonals. No new video or cloud GPU was requested.

The clip has no ground-truth 3D motion. These contact metrics do not establish correct hidden
limb motion or action fidelity. The full-body-turn clip's first-72-frame left/right correlations
are weak in both the previous and corrected output; do not attach the README's stronger
split-screen/single-panel gait numbers to this separate clip.

## Visual and export verification

The reference column renders the native source animation. A preliminary BVH reference was
discarded after a vertex comparison showed it lost the source clip's animated hip translation.
The final reference render's vertices match the cached ground truth exactly.

Candidate GLBs map all 24 bones and contain 96 frames at 24 fps, 1,728 vertices, and 576 faces.
Evaluated Blender vertices match the solved candidates within 0.00000051 mesh diagonals.
Reimporting the exported GLBs preserves motion within 0.00000056 diagonals. Original mesh,
rig, and material setup were reused; no topology or texture changes were requested.

Sampled frames from fitted-side and unseen-front cameras were visually inspected. The side
view is close to the source, but the front view still reveals body lean and limb-placement
differences, especially in Run. This is a measured improvement, not complete motion recovery.
Game-engine import, exhaustive self-intersection checks, UV QA, and broader pose coverage
remain untested in this slice.

Local review artifacts:

- `experiments/out/refinement_review/walk_comparison.mp4`
- `experiments/out/refinement_review/run_comparison.mp4`
- `experiments/out/generated_hinge/side_high/preview.mp4`
- `experiments/out/generated_hinge/side_high/animated.glb`
- `experiments/out/refinement_review/verification.json`

Compact measurements: [refinement-ablation.json](refinement-ablation.json).

Reproduce from `/path/to/animagic`:

```sh
.venv/bin/python experiments/exp_refinement.py --variants both hinge --out experiments/out/refinement_fixed
.venv/bin/python experiments/exp_generated_hinge.py
.venv/bin/python experiments/render_refinement.py
.venv/bin/python experiments/compose_refinement.py
.venv/bin/python -m pytest -q
```

The comparison renderer expects the preserved pre-fix candidates in `experiments/out/refinement/`.
Rerunning the full ablation under corrected code overwrites that directory with corrected cases;
use a different `--out` to preserve the comparison. The original baseline source is commit
`6a46b1e`; prior observation-mask support was inactive during this ablation.

Validation: **17 tests pass**, including the reproduced hinge regression and legacy solver path.

## Next slice

Keep the correctness fix. Do not select different refinements by recognizing Walk versus Run
from these two examples. First separate validation and production cleanup semantics, then
measure source-camera depth errors on another character/action with known motion. The remaining
unseen-view differences support investigating missing 3D motion, but any motion prior needs
independent validation and gait-aware behavior.
