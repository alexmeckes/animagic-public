# Salvage walking head stability

**Decision: retain as a head-motion improvement on this walk; no general pipeline
promotion or whole-animation approval.** Codex review, 2026-09-12. The user found
the preceding correction better but rejected the head bobbing. This candidate
has not yet received user review.

## Diagnosis and bounded change

The [reference-calibrated walk](salvage-reference-consistency.md) copies Neck global
rotation exactly into the leaf Head joint. Head orientation reaches 64 degrees
from neutral and changes at up to 396 degrees/second. The source's visible head
principal-axis angle spans only 14.63 degrees. Head joint height varies by 0.02254
rig units; this trial leaves that translation intact and addresses rotation only.

One deterministic local test replaces Head global orientation, keeping all joint
positions and all other rotations fixed. Extract the largest cyan head component
from every original source frame with the existing color-region detector. Its PCA
axis gives image-plane tilt relative to the original neutral source render. Smooth
that angle with Gaussian sigma=2 source frames at 24 FPS, then sample it at the
existing 64 reconstruction times. Component eigenvalue ratios range 1.44–1.57;
all exceed the declared 1.2 axis-reliability check.

Apply the negative image tilt as a rotation about the source camera's optical
axis. Other orientation degrees of freedom use the neutral Head orientation as
a prior. Local Head rotation therefore compensates for the noisy Neck rotation.
No neck position, body pose, skin, source video, GPU output or solver default changes.
This runs after decoding on the saved SkinTokens rig, with local NumPy/OpenCV and
Blender only. No new GPU inference or video generation ran.

## Evidence and limits

Observed evidence is the visible head component/axis in this source. Its principal
axis is a 2D shape cue, not measured 3D head orientation; the fixed camera, region
mapping and neutral unobserved orientation remain priors. The straight walk shows
roughly steady facing in sampled source views, making this a reasonable bounded
test. It must not automatically apply to head turns, nods or falls. No independent
dynamic head-orientation truth, held-out source frames or new pose controls were
used. Same-source silhouette scores are development measurements, not validation
of hidden yaw/pitch or broader generalization.

## Results

| Metric | Before | After |
| --- | ---: | ---: |
| Peak Head angular speed, degrees/s | 396.45 | 41.91 |
| Mean Head angular speed, degrees/s | 114.88 | 12.69 |
| Maximum head-vertex acceleration, rig units/s² | 17.27 | 6.43 |
| Mean visible head-center error, native pixels | 12.97 | 10.99 |
| Mean normalized head-silhouette IoU | 0.8758 | 0.9117 |
| Maximum neck/head edge stretch | 1.992× | 1.617× |
| Neck/head edge stretch p99 | 1.0766× | 1.0813× |

Peak angular speed decreases 89.4%, with source placement/shape agreement also
improving. Lower motion alone is not the acceptance criterion. Maximum neck/head
stretch improves, while p99 stretch regresses slightly; retain both measurements.
The semantic depth renderer measures visible head shape and placement separately
from the fitted source PCA angle.

Original and alternate mesh views at frames 0, 18, 36 and 54 show a steadier head
with much less sideways nodding/turning. Existing body sway, arm placement and foot
contact problems remain. The head's position is unchanged, so any remaining
translation inherited from the body is not claimed fixed.

## Preservation and stage decisions

All 22 joint positions, all 21 non-Head rotations, hands/feet and every vertex
without Head influence are unchanged to numerical precision. The Head remains
a leaf, so compensating its orientation does not change the skeleton's lengths.
Blender/FK parity, proper rotations, frozen input hashes and normal/slow video
integrity are recorded in `validation.json` and `render-audit.json`.

Reviewer: Codex, 2026-09-12. This local head-motion change is retained based on
sampled source/mesh review and numeric preservation. Whole-body motion, contacts
and rig qualification remain unresolved/rejected as documented previously.
Deformation has only this sequence's checks; ending, subframes, engine export,
roundtrip and generalization were not newly qualified. Videos were fully decoded
for integrity, not continuously watched. No user acceptance is inferred.

The workflow learning is to supply orientation evidence or an explicitly scoped
prior for leaf joints such as Head. A short noisy neck direction should not
silently become measured head facing. Measure orientation/translation separately,
and retain unobserved axes rather than applying a neutral-facing prior to every
action.

Artifacts under [`experiments/out/salvage_walk_head_stability`](../../experiments/out/salvage_walk_head_stability):

- [Source / before / after](../../experiments/out/salvage_walk_head_stability/comparison.mp4),
  [slow comparison](../../experiments/out/salvage_walk_head_stability/comparison-slow.mp4),
  [alternate view](../../experiments/out/salvage_walk_head_stability/other-view.mp4).
- Baseline/candidate motions, source-axis observations, per-frame visible-mask
  metrics, preservation checks, mesh phase sheets, protocol and hash-bound review.

Reproduction: `.venv/bin/python experiments/salvage_walk_head_stability.py` in a
fresh output folder; background Blender with `render_salvage_walk_head_stability.py`;
then `.venv/bin/python experiments/review_salvage_walk_head_stability.py`.
The main script refuses to overwrite a completed candidate.
