# Hurdle: retaining refreshed decoder anchors

The user rejected the prior overlap result: “the tail and back legs are still
messed up.” This trial remains on the same beagle/hurdle and the novel-motion
video-reconstruction path. The prior outputs and hash-bound rejection remain
intact; `user-feedback.json` in the new case binds the feedback to that candidate.

## One controlled intervention

Reuse `dog_actionmesh_hurdle_decoder/checkpoint/`: the exact initial native mesh,
31 motion latent tensors and timestamps. No video, masks, anchor or Stage I motion
is regenerated. Only the temporal mesh decoder is loaded. First replay stride-8
with its original first-write policy and require exact output-file hash parity;
stop before the candidate if parity fails.

For the candidate, `ReplacingBank` overrides `MeshBank.update` with `replace=True`.
It retains the later overlapping reconstruction before that frame is selected as
a subsequent window's anchor. The original pipeline decoder, model, stride 8,
window schedule, starting mesh and latent tensors are unchanged. This is a fixed
last-write policy, not a learned or geometry-aware quality selector: later output
might be worse, which is why this remains a bounded experiment.

| Window | Decode frames | Final candidate frames retained |
| --- | --- | --- |
| Anchor 0, context 0–15 | 1–15 | 1–8 |
| Anchor 8, context 8–23 | 9–23 | 9–15 |
| Refreshed anchor 15, context 15–30 | 16–30 | 16–30 |

The original frame 0 stays unchanged. Frames 9–15 now use the second window,
including three primary crouch poses. The final window uses the refreshed frame
15 instead of its damaged first reconstruction. Save every candidate window's
raw predictions to distinguish redecoding from final frame ownership.

## Checks and limits

- Replay hash parity against the rejected stride-8 baseline before the candidate.
- Input checkpoint hashes and exact latent hashes before/after decoding.
- All 31 raw poses from fixed common side/opposite/quarter cameras and source.
- Fixed tail and two hind-foot patches: edge strain and triangle-area collapse.
- Crouch and front-foot fidelity, torso/head shape and whole-action progression.
- Every transition, especially 8→9, 15→16 and 23→24. Do not move a pop elsewhere.
- Keep world trajectory, calibrated contacts, original-mesh transfer, SkinTokens,
  engine playback and generalization unqualified.

`experiments/run_hurdle_reanchor_gpu.py` is the worker;
`experiments/dispatch_hurdle_reanchor.py` manages one bounded job, retrieval and
shutdown. The actual `ReplacingBank` class was tested locally against the saved
upstream bank for frame ownership, overlapping replacements and refreshed anchor
selection. The GPU replay matched exactly; the candidate failed visual/deformation review, as recorded below.

## Result: reject the last-write policy

The replay was byte-identical to the previous stride-8 output. All 31 latent
hashes remained unchanged. Saved individual window predictions assemble exactly
into the returned candidate; frames 0–8 are unchanged. No anchor generation,
Stage I prediction, source generation, SkinTokens, rig fit or transfer ran.

The central assumption failed: a later reconstruction of frame 15 was **not a
cleaner anchor**. Regional edge absolute log-strain p95 at frame 15 changes:

| Region | Prior frame 15 | Refreshed frame 15 |
| --- | ---: | ---: |
| Tail | 0.976 | 1.087 |
| Positive-X hind patch | 0.721 | 1.008 |
| Negative-X hind patch | 0.474 | 0.613 |

The tail still curls at frame 15 and develops the fork-like shape in the final
window. The preceding candidate's single tail during frames 16–23 is lost.
At frame 20, tail strain grows from 0.731 to 1.519, positive-X hind strain from
0.773 to 1.402, and negative-X hind strain from 0.620 to 0.842. The positive-X
hind patch's collapsed-triangle fraction grows from about 0.3% to 5.3% there.

Some ending hind metrics improve: final collapsed-triangle fractions fall from
15.7% to 7.3% and 8.9% to 1.1% for the two patches. The paws remain visibly
flattened/curled and incorrectly shaped. Final tail strain worsens from 1.303 to
1.449. These mixed measurements do not qualify the geometry.

The old 23→24 transition becomes smaller: tail p95 vertex movement / opening
height falls from 0.1949 to 0.0472, and whole-mesh movement from 0.0682 to about
0.038. This is smoother movement between still-malformed poses. The opening
0–8 remains exact; later crouch poses still lack sufficient source elbow folding.
Front-foot pairing stays close but cannot establish complete pose correctness.

All 31 poses were reviewed in ordered sheets from both sides and a three-quarter
view, plus an enlarged frame-20 render. The whole leap/landing remains recognizable
and the torso compact; tail, paw/chest shape and source crouch remain rejected.
No real-time or engine playback review is claimed.

## Decision and next direction

Keep both decoder tests as failed repairs with useful diagnostic evidence. Do
not promote either more overlap or unconditional replacement as a general fix.
The window policy contributes to continuity and propagation, but malformed local
geometry also appears inside a window. Existing evidence still does not establish
whether the first deformation comes from latent motion, the displacement decoder,
or both. Calling the first-write policy a universal bug was too strong; the
replacement test shows it cannot be changed on the assumption that newer is better.

Further work should test preservation of local shape/anatomical structure while
following the recovered motion, with tail thickness and limb/paw volume checked
against source poses. Use an independent known-motion case to detect lost bends
or motion fidelity. The specific constraint/representation is not implemented or
validated by this trial. Avoid another stride/overwrite sweep or cosmetic
smoothing as a substitute for that evidence.

Artifacts are in `experiments/out/dog_actionmesh_hurdle_reanchor/`: three comparison
MP4/GIFs, nine full-pose sheets, native window predictions, paired measurements,
protocol, preserved feedback, validation and hash-bound workflow review. All
remote manifest files were retrieved and verified before shutdown; all three
MP4s decode fully. The GPU ended EXITED after 434.6 seconds. Imports took
309.8 seconds, decoder loading 5.6 seconds, and the two decodes about 63 seconds.
