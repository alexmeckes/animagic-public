# Salvage wrist alignment repair

The user explicitly rejected the follow-through result: “the hands bend and look
completely unnatural.” That rejection supersedes the earlier comparison-only
status of `salvage_hand_followthrough/candidate.npz`. This new trial starts from
the authored collapse seed and removes the added flex/stagger. The earlier
finger-rig diagnosis did not account for the actual wrist bend.

## Cause, scope and change

The authored seed independently forces hands toward a world-flat orientation
while the forearms are angled downward. Relative hand/forearm rotation reaches
50.27° near impact. That number includes orientation differences in the rig's
rest basis; it is not an anatomical injury threshold. Sampled poses show the
unwanted kink that the user identified.

One fixed trial aligns forearm roll to the intended palm orientation while
preserving the elbow-to-wrist direction, then limits hand rotation relative to
that forearm to 18°. The repair blends in over source frames 20–45. The 18° value
is a conservative authored prior for this trial, not a universal wrist limit.
There is no source fitting, parameter sweep or additional finger motion.

All joint positions are frozen to `salvage_collapse_fall/default.npz`; rotations
outside forearms/hands are unchanged. Original SkinTokens rig, skin and material
remain. The action is still the five-second, 24 FPS authored Salvage forward fall,
with world Z up, character forward −Y and an imposed one-shot hold. Distances are
rig units. No new remote inference or rigging ran.

## Results and review

Outputs are in `experiments/out/salvage_wrist_alignment/`: `candidate.npz`,
`candidate.blend` (action `WristAlignment`), `preview.mp4`, and fixed-camera
`side.mp4` / `orthogonal.mp4` comparisons. Review and scripts are bound to exact
artifacts by `review-hashes.json`.

| Measure | Authored baseline | New alignment |
| --- | ---: | ---: |
| Maximum relative wrist rotation | 50.27° | 18.002° |
| Maximum relative wrist rotation after frame 45 | 50.27° | 18.00° |
| Maximum mesh penetration | 0.001103 | 0.001103 |
| Left / right hand penetration | 0 / 0 | 0 / 0 |
| Arm edge stretch p99 | 1.61856 | 1.61478 |
| Source fit mean, px | 104.39 | 104.26 |
| Reused held-out mean, px | 95.92 | 95.82 |
| Maximum hand orientation step | 7.38° | 11.23° |
| Left hand peak vertex acceleration | 8.60 | 10.92 |
| Right hand peak vertex acceleration | 8.63 | 11.32 |

Joint positions match to floating-point tolerance and vertices with no forearm/hand
influences are identical. Unlike the rejected follow-through trial, contact-region
surfaces do change: maximum coordinate difference after frame 49 is 0.04171.
Mean support height improves slightly (left 0.01497→0.01183, right
0.01305→0.01179), but material-point sliding increases slightly (left
0.01530→0.01598, right 0.01589→0.01647). Frozen wrists do not establish frozen
surface contacts; `support-audit.json` preserves these differences.

Codex sampled visual review on 2026-09-13 covers side frames 48/53 and orthogonal
frame 48. The pre-impact hand follows the forearm more directly and the sharp kink
is reduced. The contact transition still turns abruptly, consistent with the
increased angular step. This is a pose-alignment improvement, not a claim of
smoother or finished animation. Fixed finger shape and prior whole-body/source
quality limitations remain.

The original and alternate comparisons and wider preview are rendered on the
actual mesh. Native Blender reload checks sample all integer and half-frame
times; exact values are in `candidate-native-playback-audit.json`. Encoded videos
are fully decoded for integrity. Continuous visual playback, independent
deformation challenges and engine roundtrip are not claimed. The original scene's
topology/UV/seam warnings remain unqualified; no geometry changes occurred.

## Decisions and next evidence

Reviewer: Codex, 2026-09-13; evidence is hash-bound in `review-hashes.json`.

- Previous follow-through: explicitly rejected by user, retained as failure evidence.
- New wrist alignment: retain for comparison; sampled kink improved, temporal quality unresolved.
- Joint/body preservation: accepted by exact checks.
- Surface support: needs review; no penetration regression, slight sliding regression.
- Deformation and finger articulation: not qualified.
- Ending: inherited imposed hold; not a new natural-settling approval.
- Native bake: scoped integrity checks; engine delivery not checked.
- Finished animation/default promotion: not approved; no inferred user acceptance.

Any subsequent contact-timing repair must solve wrist orientation and arm motion
together. A hard wrist limit alone trades bend for a faster palm turn. Do not
attribute this bend to missing finger bones or add finger animation to conceal it.

Scripts: `experiments/salvage_wrist_alignment.py`, `render_wrist_alignment.py`,
`review_wrist_alignment.py`, and `preview_wrist_alignment.py`. Generation refuses
an existing output directory; the original candidates remain intact.
