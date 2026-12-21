# Turning hop: direct reconstruction of the failed poses

**Result: useful upstream diagnosis. Direct single-image reconstruction produces
much cleaner takeoff, jump and crouch surfaces than both saved Stage I readouts.
The opening control is exact. These are separate poses, not a repaired animation.**

The prior Stage I overlap experiment reduced some mesh stretch but retained a
broken jump and severe tracking ribbons. This test stays upstream: can the same
image produce a coherent, source-like pose through ActionMesh's single-image
TripoSG model (Stage 0), before temporal shape prediction or point tracking?

## Frozen comparison

Five frames selected before inference: opening 0, takeoff 16, failed turn/jump 17,
landing 18 and compression 19. Use the exact RGB images saved after the previous
whole-sequence conditioning, not newly cropped or centered images. Retain both
the original and stride-8 Stage I independent shape readouts as frozen comparisons.
No Stage I or Stage II generation is repeated in this experiment.

Each direct call uses the cached TripoSG model, float16, seed 44, 100 steps,
guidance 7.5, 2,048 tokens, flash extraction depth 9 and bounds ±1.005. Invoke the
unchanged parent pipeline with the same latent-capture callback as the ActionMesh
wrapper, solely to retain its raw extraction arrays. The opening must match the
original latent, raw surface and seed-44 postprocessed anchor exactly. Stop on
any mismatch before interpreting challenge poses.

Keep every extracted triangle and detached part. Omit only unused extraction-grid
vertices when rendering and measuring surfaces. Process the opening only for the
replay control; no challenge mesh decimation, component filtering, smoothing,
alignment, scaling or repair. Use the frozen common render cameras from opposing
sides and a quarter view, with explicit clipping checks.

## Interpretation limits

A direct reconstruction with better anatomy and the correct visible pose would
make the motion-conditioned prediction route a promising repair target: the
shared spatial decoder would have demonstrated a more useful readout for that
image. It would not prove hidden limb placement or identify a particular Stage I
bug. The routes also differ in image conditioning and denoiser, not only history.

If direct reconstruction is also broken, this test alone cannot separate image
visibility, generation priors, spatial decoding or extraction errors. A coherent
standing dog does not count as a successful jumping pose. Measure component
fractions separately from visual anatomy and source fidelity; global surface
agreement cannot approve a damaged paw.

Direct shapes infer identity, scale and orientation independently. They have no
shared vertex identities, calibrated world transforms or skeleton. Five good
static reconstructions would still not constitute a motion sequence or justify
directly feeding incompatible latents/meshes into the tracker. Keep SkinTokens as
the final delivery rig; no rig fit or game export is part of this diagnostic.

Artifacts: `experiments/out/dog_turn_hop_direct_shapes/`.
Scripts: `experiments/*turn_hop_direct_shapes*.py`.
Budget: one GPU session, five Stage 0 calls, 1,800-second worker timeout, no sweep.

## Observed result

The opening latent, raw extracted vertices/faces and postprocessed anchor
vertices/faces all match the original exactly. No cleanup is used for the four
challenge frames. Frame 17, where the motion-conditioned readouts lose limb
continuity and fragment, instead reconstructs a recognizable low-poly dog with
a coherent body and distinguishable bent/raised forelegs. Frame 16 retains the
raised-foreleg takeoff pose; frame 19 retains a low front-body crouch with forelegs
extending forward. The direct route does not simply return the standing opening
pose. Landing frame 18 is also much less fragmented.

| Frame / source time | Original Stage I components | More-history Stage I components | Direct Stage 0 components | Direct largest surface component |
| --- | ---: | ---: | ---: | ---: |
| 0 / 0.00 s | 1 | 1 | 1 | 100% |
| 16 / 2.67 s | 54 | 62 | 1 | 100% |
| 17 / 2.83 s | 123 | 143 | 1 | 100% |
| 18 / 3.00 s | 97 | 109 | 4 | 99.99973% |
| 19 / 3.17 s | 99 | 107 | 1 | 100% |

These are nonzero-area connected components of all raw extracted triangles, not
post-filtered meshes. A connected surface can still have merged or wrongly placed
limbs; the table supports the visible fragmentation reduction rather than proving
correct anatomy. Direct limb proportions, hidden-side joints, foot orientations
and relative pose scale/heading are not independently qualified. The direct
reconstructions also recover the source's broad faceted appearance much better
than the noisy motion-conditioned surfaces.

**Inference:** the shared spatial decoder/extractor can produce a substantially
cleaner readout for these challenge images. The temporal prediction/conditioning
route is therefore a stronger repair target than assuming the jump is inherently
unrepresentable by the spatial decoder. This does not establish a specific Stage I
bug or prove that its latent vectors are outside the training distribution. No
Stage II tracking call was made on the new shapes; its known tearing is unresolved.

## Review and verification

Agent inspection covered all five selected poses against both frozen Stage I
versions, in six ordered comparison sheets from opposite sides and quarter view.
The direct jump was also inspected at full size from both sides, along with the
side-view crouch and the final comparison layout. The cameras are fixed across
methods and poses, with every used surface vertex inside the frame. There is no
per-pose registration or screen-size normalization. No between-sample motion or
real-time playback is claimed for this static experiment.

One cached A100 session ran five Stage 0 calls (approximately 17–22 seconds each).
Imports took 242 seconds, the worker 390 seconds and the complete pod session
449 seconds. All 18 remote manifest files were retrieved and hash-verified; the
recorded final GPU state is EXITED. Validation also checks 30 frozen source files,
all finite surfaces and 30 comparison images. The exact executed worker, inputs,
upstream source hashes and TripoSG commit are preserved in the protocol.

`workflow-review.json` records **accepted for further diagnosis**, with export
false and explicit user acceptance null. Neither this decision nor the connected
meshes approve the original rejected animation. SkinTokens and its binding are
unchanged. No new video, Stage I, Stage II, rig fit, game export, engine check or
held-out generalization test ran.

## Next bounded question

Test whether a cleaner direct jump pose can constrain motion generation inside
ActionMesh. First establish compatible character proportions, scale and orientation
with the opening representation; independently generated shapes must not be
treated as interchangeable anchors or shared vertex trajectories. Then compare
the resulting Stage I shapes before testing tracking. This is a proposed follow-up,
not an implemented anchor integration or permission to promote direct per-frame
reconstruction as an animation pipeline.
