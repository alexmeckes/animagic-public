# Salvage walk-first diagnostic

**Decision: keep as a simpler failing reconstruction case; do not add the tumble yet.**
Codex review, 2026-09-12. The source shows a recognizable walk, but reconstruction
still produces lateral lean, incorrect arm placement, asymmetric foot heights and
mesh distortion. Walking exposes problems that do not depend on the fall.
No user acceptance or production readiness is inferred.

## Intent and provenance

The user proposed validating walking before a walk → stumble → fall. This first
stage uses the same Salvage deckhand and unchanged conditioned SkinTokens rig.
It tests video reconstruction, not direct transfer of a known walking animation.
The baseline is the existing integrated MoCapAnything/geometric route used on
the fall, with no new pose solver, manual landmark repairs or skin changes.

One new five-second source was generated through the existing
[fal image-to-video endpoint](https://fal.ai/models/google/gemini-omni-flash/v1.1/image-to-video/api).
It requests an in-place walk with four alternating steps and a final standing
hold, using the existing side-high tracking-color image. In-place motion keeps
the character framed; it does not establish a world-space travel trajectory.
The generated video is 120 frames at 24 FPS. There was no regeneration sweep.

One integrated recovery then ran local RMBG foreground extraction, float32 image
features, MoCapAnything prediction, minimum-swing geometric decoding, skeleton
review, Blender skinned export and existing quality/reimport checks. The original
paired cameras and three-quarter neutral reference were reused. The configuration
calls the source camera `side`; its matrix is the saved side-high source camera.

Actual services: fal video generation, local Apple MPS inference and Blender.
No new SkinTokens prediction, remote GPU pod, H3 orbit or learned-model training.
The existing rig still needs qualification. Relative to the saved fall integration,
foreground extraction now uses the route's RMBG mode instead of a supplied
black-matted clip; this is a comparison limitation, not an isolated action-only
ablation. Inference and reconstruction consume 64 samples at 12.8 FPS.

## Evidence, priors and unknowns

The source was reviewed at twelve timestamped frames. It shows alternating boot
positions, modest arm swings, consistent broad facing, full framing and a settled
ending. This was sufficient for a diagnostic run, not validation of perfect source
mechanics. Short legs still overlap, exact depth/camera consistency is unknown,
and generated texture regions do not establish 3D joint correspondence.

The pipeline saved all masks/crops with no reported edge-touch frames. Selected
crops in the skeleton sheet retain the actor, including the stepping boots.
Mask coverage was visually sampled, not exhaustively certified. The floor is the
rest mesh's bottom; root travel and contact phases are not recovered by this
decoder. In-place support speed needs an inferred belt velocity, which this test
does not supply. Therefore reported surface speed is not a no-slip measurement.

## Results

| Check | Result | Interpretation |
| --- | ---: | --- |
| End-to-end local reconstruction/export | 29.31 s | Excludes fal generation and subsequent independent rendering |
| Input worker / feature worker | 7.76 / 5.91 s | Local stages, not remote GPU startup |
| Network prediction | 0.99 s | Prediction worker including overhead: 3.13 s |
| Inferred segment lengths / rig rest lengths | 0.338–1.948 | Recovered joints are not a rigid skeleton |
| Decoded fixed bone-length error | 1.67e-16 rig units | Technical constraint passes despite incorrect motion |
| Root-to-head lateral tilt in rest heading | −12.77° mean; 18.52° peak absolute | Diagnostic heading convention; not a recovered heading estimate |
| Left boot minimum surface height | +0.02209 rig units | Never reaches the assumed floor |
| Right boot worst penetration | 0.05348 rig units | Strong asymmetry under the same floor assumption |
| Leg-region edge stretch maximum | 4.431× | Regions overlap on seam edges; not independent left/right failures |
| Torso / arm edge stretch maximum | 2.789× / 3.791× | Existing binding on the predicted motion remains unqualified |
| Blender joint-head / saved FK difference | 1.67e-7 rig units | Diagnostic pose application agrees numerically |

Sampled mesh views show recognizable stepping but a hunched/tilted upper body,
spread arms, uneven leg placement and distorted overalls. The alternate view
makes the arm spread and lateral posture clearer. These errors are already
visible near the initial standing pose. The raw inferred joints, learned-rotation
skeleton and geometric-decoder skeleton disagree; restoring segment lengths
cannot establish that the predicted directions, depth and orientation are correct.

This localizes a failure to motion recovery before the tumble, but does not prove
that skinning, foreground conditioning or camera assumptions are correct. The
existing rig can amplify bad poses. A mesh-quality metric alone cannot distinguish
all those causes. The next useful control is known, rendered walking motion on
this character with retained 3D truth, using the same inference and per-foot
review. That would separate input/joint recovery, rotation decoding and skinning
without another complex fall source or regional repair.

## Stage decisions and limits

| Stage | Decision | Evidence / limitation |
| --- | --- | --- |
| Intent and rig | needs_review | Target/rig reused; prior rig qualification remains unresolved |
| Source action and visibility | needs_review | Suitable for this diagnostic; sampled source/crops, hidden depth unknown |
| Whole-body skeleton | rejected | Incorrect upper body and asymmetric foot recovery on a simple walk |
| Contacts and temporal behavior | rejected | Assumed-floor contact fails; belt velocity and physical contacts unknown |
| Deformation | rejected | Visible distortion and large regional stretch; no independent challenge-pose qualification |
| One-shot ending | needs_review | Source settles; reconstructed ending not qualified by the pipeline |
| Export and engine | needs_review | Diagnostic GLB/BVH created and reimported; no engine playback approval |

The shared pipeline summary remains `needs_review` with an empty approved
`export`; file creation does not approve the animation. The agent's motion-quality
decision for this test is rejection. Visual review used source, skeleton and mesh
phase sheets; normal/slow videos were fully decoded for integrity, not continuously
watched. No new continuous/subframe, engine, loop or generalization claim is made.
The walk-first gate therefore stops progression to a new tumble source.

## Reproduction and artifacts

Scripts: `experiments/salvage_walk_first.py prepare` then `generate`, followed by
hash-bound source review and `experiments/recover_salvage_walk_first.py`, all using
`.venv/bin/python`. Generation resumes its saved request ID; uncertain submissions
cannot automatically resubmit. Completed reconstruction stages are hash-verified
and reused. `render_salvage_walk_first.py` runs in background Blender;
`review_salvage_walk_first.py audit` and `package` inspect the frozen result.

Outputs: [`experiments/out/salvage_walk_first`](../../experiments/out/salvage_walk_first).

- [Source versus character](../../experiments/out/salvage_walk_first/comparison.mp4),
  [slow comparison](../../experiments/out/salvage_walk_first/comparison-slow.mp4),
  [alternate view](../../experiments/out/salvage_walk_first/other-view.mp4).
- [Source phases](../../experiments/out/salvage_walk_first/source-phases.jpg),
  [mesh comparison phases](../../experiments/out/salvage_walk_first/comparison-phases.jpg),
  [alternate phases](../../experiments/out/salvage_walk_first/other-view-phases.jpg).
- `protocol.json`, `recovery-protocol.json`, `source-review.json`, `metrics.json`,
  `render-audit.json`, `validation.json`, `workflow-review.md`, `review-hashes.json`.
- `stages.json` points to the integrated immutable inputs, features, predictions,
  skeleton views, motion, GLB/BVH and bake/reimport artifacts under the character's
  `walk-first-diagnostic--side--mocapanything--one-shot` concept directory.

The exact evidence and report are hash-bound. Preserve this failed walk alongside
the fall when testing future pipeline changes; neither becomes a passing default.
