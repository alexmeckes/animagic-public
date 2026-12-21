# Salvage hand follow-through

User feedback on the authored collapse: “the hands looks a little mechanical.”
The wrist-only trial adds modest reach variation but does not resolve the fixed,
spread finger pose. Retain the comparison; do not promote this as a solved hand
animation. Reviewer: Codex, 2026-09-13. No user acceptance is inferred.

## Contract and controlled change

Local polish of `salvage_collapse_fall/default.npz`, the authored seed, not its
rejected video fit. Original Salvage SkinTokens rig, skin, source camera and
five-second 24 FPS one-shot remain. Z up, forward −Y, distances in rig units.
No video fitting, remote inference, binding edits or new finger controls ran.

One fixed candidate: delay the right reach by at most 1.5 frames during source
frames 20–48; preserve limb lengths with analytic IK and shortest-arc orientation
updates. During reach the hands follow the forearms with up to 12°/8° authored
flexion, then prepare the existing flat pose by frame 49. Non-arm bone transforms
are frozen throughout. Every bone and full mesh surface from frame 49 onward is
exactly unchanged, including the existing landing and ending limitations.

Timing, flexion and palm preparation are authored priors, not observed new video
evidence. The rig has one bone per hand and no finger joints. Anatomical finger
curl, thumb motion and independent contact roll cannot be supplied by these wrist
controls. Hidden depth and generalization remain unknown. This single trial did
not sweep parameters or replace the baseline.

## Evidence

`experiments/out/salvage_hand_followthrough/` contains `candidate.npz`,
`candidate.blend` (action `HandFollowThrough`, Blender frames 1–120),
`preview.mp4`, and `side.mp4` / `orthogonal.mp4` comparisons. Protocol and review
hashes bind the artifacts and scripts. Full metrics are in `metrics.json`.

| Measure | Authored baseline | Wrist candidate |
| --- | ---: | ---: |
| Source fit mean, px | 104.39 | 105.36 |
| Reused held-out mean, px | 95.92 | 96.99 |
| Arm edge stretch p99 | 1.61856 | 1.61774 |
| Maximum mesh penetration | 0.001103 | 0.001103 |
| Left hand peak orientation step, degrees | 7.38 | 7.91 |
| Right hand peak orientation step, degrees | 7.38 | 8.92 |
| Right hand peak vertex acceleration | 8.63 | 13.38 |

Maximum surface difference from frame 49 onward is exactly zero. Vertices without
arm influence are unchanged throughout. Hand penetration remains zero. Source
alignment regresses slightly and right-hand catch-up increases acceleration; this
is not a quantitative smoothing improvement. Existing held-out frames are reused
development checks, not independent 3D validation.

Sampled visual review includes source-view frames 30/38 and `side-phases.jpg`
(24/30/38/43/48/53). Wrist differences are subtle and the rigid finger silhouette
persists. Alternate-view comparison is packaged, but continuous normal/slow
playback and independent finger/contact articulation were not visually reviewed.

Generation checks verify rotations, exact protected motion and FK consistency.
The saved Blender action was independently reloaded and checked at 239 integer
and half-frame times (`candidate-native-playback-audit.json`). Video files were
fully decoded for integrity. The original scene's topology/UV and seam warnings
remain unqualified; no new geometry, scene-wide validation or engine roundtrip is
claimed.

## Decisions

Codex, 2026-09-13, with exact evidence bound in `review-hashes.json`:

- Intent / original rig reuse: accepted for this scoped trial.
- Whole-body and ending: preserved exactly from the reviewed but unapproved seed.
- Hand visual quality: needs review; mechanical finger pose remains unresolved.
- Support preservation: accepted numerically for source frame 49 onward only.
- Temporal quality: needs review; catch-up acceleration regresses.
- Deformation / independent challenge poses: not qualified.
- Native bake: scoped integrity checks passed; engine delivery not checked.
- Delivery/default promotion: not approved. Keep the baseline and this comparison.

The next substantive hand improvement is a relaxed finger/thumb pose with
articulation or corrective shapes, followed by a hand-open/contact transition on
frozen body motion. More wrist timing alone cannot change the finger silhouette.
Any such rig/skin change needs separate hand poses and support-surface checks.

Reproduction scripts: `experiments/salvage_hand_followthrough.py`,
`render_salvage_hand_followthrough.py`, `review_hand_followthrough.py`, and
`preview_hand_followthrough.py`. Generation refuses an existing output directory.
