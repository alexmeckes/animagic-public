# Fresh goat: rear-up and quarter-turn

This is a new-character and new-action generalization test of the production pipeline at `4b19009`. It generates a fresh mountain goat with [Hunyuan3D v3 via fal](https://fal.ai/models/fal-ai/hunyuan3d-v3/text-to-3d/api), prepares and rigs it with SkinTokens, generates one eight-second Omni clip, tracks it with CoTracker, solves/refines/cleans its skeleton, routes the representation, exports it, and runs the final mesh quality gate.

The action asks the goat to rear onto its hind hooves, lower its front hooves, turn left by 90 degrees using short steps, and settle for the final two seconds. This changes body proportions and tests two-foot support plus rotation/occlusion. There is no known 3D ground truth.

## First-run result

**The full pipeline and export integrity passed; motion quality failed (`needs_review`).**
The recovered mesh performs a recognizable rear-up and return to standing. The front-leg
silhouettes deform during the raised pose, and the shared gate flags all four hoof/leg
regions for deformation, sliding and sole support. Neither the sampled source frames nor
the reconstruction shows a clear 90-degree turn, so this part of the failure starts in
video generation.

| Measurement | Result |
| --- | --- |
| Router's first-pass normalized fit | 0.254% of character height, below 2% threshold; skeletal selected |
| Whole-mesh floor penetration | 2.138% of rest diagonal, worst at 1.833 s |
| Final-second peak vertex speed | 40.94% of diagonal/s; strict ending check fails |
| Actual GLB roundtrip error | 0.0000675% of diagonal; passes |
| Production code and policy | All 60 Python source hashes unchanged during the run |
| GPU after completion | Verified `EXITED` |

These are internal diagnostics against inferred ground/anatomy, not ground-truth 3D
accuracy. Maximum edge-strain failures can involve very short local edges; the full
report retains per-region worst times and failing frames. The visual review independently
shows front-leg shape problems. Automatic cleanup repair remains disabled.

Character preparation took 456 seconds including startup; the concept took 449 seconds.
The concept includes video generation (38.9 s), tracking (213.3 s), solve/refinement/cleanup
(146.8 s), skeletal export (16.8 s), then final export inspection. Tracking used 2,500 initial
points plus 1,186 reseeded points. One successful action video was generated. The conditional
vertex-cache fallback was not selected.

### Local evidence

- `experiments/out/fresh_goat/review/comparison.mp4`: eight-second source plus three actual-export views.
- `experiments/out/fresh_goat/review/`: sampled raised, lowering, stepping and ending poses, camera parameters and rendering logs.
- `experiments/out/fresh_goat/candidates/goat_rear.glb` and `.bvh`: clearly marked review candidates, with hashes and status.
- `assets/gen/goat_fresh/goat.glb`: untouched new model.
- `runs/goat-fresh/concepts/the-mountain-goat-begins-standing-on-all-four-ho--side_high--tex--one-shot/quality/report.json`: complete per-frame diagnostics.
- [fresh-goat-results.json](fresh-goat-results.json): compact provenance, measurements, timings and visual assessment.

This adds a fresh character/action failure case for future shared fixes. Improving the
rear-up on this goat must also preserve the existing raccoon, fox and biped regressions.

## Frozen setup

- The ordinary shared production settings are frozen before generation: 300 IK iterations, two passes, `cleanup=lock`, `side_high` input view, one-shot playback, eight seconds, and a 5,000-vertex decimation target. The actual decimated mesh has 7,894 vertices; rig preparation produces 7,977 vertices and 8,133 triangles.
- Optional reshoot, 3D prior, mirrored-leg completion, and experimental contact cleanup are not enabled. Conditional reconstruction follows the production router.
- One successful model and one action clip; no quality-based selection, animation-specific tuning, or regenerated better-looking take.
- The first Hunyuan model request was rejected by its content checker before producing output. A shorter, benign goat description succeeded. Both prompts and request records are preserved; this was an operational retry, not candidate selection.
- SkinTokens produced 35 bones, zero unweighted vertices, and four detected hoof regions. The prepared neutral pose was visually inspected; extreme-pose quality is evaluated on the new animation.
- The original generated model has 40,000 triangles, one mesh/material, no skeleton, and no animation. Source neutral views show four separated legs. Neutral appearance does not establish deformation readiness.

The full protocol records exact prompts, settings, source hashes and baseline commit in `experiments/out/fresh_goat/protocol.json`. The rejected request's protocol is kept alongside it. The model request/result and original GLB are in `assets/gen/goat_fresh/`.

## Reproduce

From `/path/to/animagic`, with the existing configured pod and credentials:

```sh
.venv/bin/python -m experiments.exp_fresh_goat generate
.venv/bin/python -m experiments.exp_fresh_goat prepare
.venv/bin/python -m experiments.exp_fresh_goat concept
.venv/bin/python -m experiments.render_fresh_goat
```

Completed requests/stages are reused. The runner only resumes the existing GPU pod and stops it in `finally` after each GPU stage. Model generation does not start that pod. The frozen protocol refuses changes to production source or solver settings on resume.

Review videos use the actual chosen export from the quality report, including the vertex-cache tier if selected. Three fixed cameras are reframed to include the motion; they do not follow the root and conceal drift. A floor is added only to the review scene. The animation artifact is not edited by review rendering.
