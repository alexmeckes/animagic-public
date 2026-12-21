# Dog turning hop: soft geometry guidance through ActionMesh

Status: rejected for animation quality; technical controls passed. Novel-motion video reconstruction on the same
AI beagle turning hop, 31 poses at 6fps. SkinTokens remains the final delivery
rig. This trial produces diagnostic meshes only; no new rig/skin, video, engine
export or model training is included. All prior rejections remain in force.

## Hypothesis and intervention

The hard independent-pose insertion failed despite passing its static conversion
check. Test whether adjusting the **existing** temporal latents through the frozen
StageII decoder can improve geometry while staying close to their original values.
This is a refinement between StageI prediction and final StageII decoding, not
a change to trained weights or a new temporal denoising run.

Reuse the saved overlap baseline and the previously aligned independent jump17.
That shape is an inferred prior fitted to an imperfect temporal prediction; it is
not calibrated observed 3D, anatomical truth or reliable heading evidence.
Optimize only latent frames16–19 inside the original window8–23, with its original
frame8 mesh anchor. All other latent values and the original topology remain
unchanged. Temporal decoder context can still change unsupplied output meshes.

One frozen configuration: eight Adam updates, learning rate0.01 on RMS-normalized
latent deltas, each changed frame projected to at most5% of original latent RMS.
Use the final iteration, not a selected best-looking intermediate. Freeze model
weights and hash-check them before/after. Activation checkpointing reduces backward
memory; its decoded predictions must reproduce the baseline as well.

Loss terms: symmetric squared sampled surface distance to clean17 (weight1),
extreme edge log strain beyond a factor of2 (0.05), triangle area below0.1 of rest
(0.05), squared vertex departure from the baseline normalized by height (1), and
normalized latent delta squared (0.01). Shape guidance applies only at17; geometry
and fidelity average over16–19. There is no global temporal smoothing objective
that could erase a jump by directly suppressing motion. The baseline tether can
nevertheless preserve existing errors, and the trust bound can limit improvement.

Fit sampling is frozen:1024 uniform valid rest triangles for geometry,1024
opening-area-weighted barycentric surface samples,2048 clean target points.
Evaluation uses the full mesh and independent shape readouts. Geometry priors
are not rigid bone constraints and do not establish contacts or hidden anatomy.

## Controls, budget and review

Before optimization, replay the full saved StageII sequence within1e-5; require
matching topology. Verify sampled decoder query positions against the full
baseline within1e-5 and require finite nonzero latent gradients with frozen
weights. No sweep or inference retry on failed quality. One cached A100 session,
2400-second worker cap, eight updates with four backward targets each, one gradient
preflight, two full sequence decodes, four changed independent spatial readouts.
Retrieve artifacts and verify pod shutdown even on failure.

Review all31 native tracked poses under frozen opposing and quarter cameras, and
four changed independent shapes. Frame17 is supplied geometry and cannot count
as newly recovered accuracy. Frames16/18/19 have no shape target but do receive
geometry priors. Frames20–30 have unchanged latents and test collateral effects
through the decoder context. First16 tracked poses must remain exactly unchanged.
Compare full-mesh strain/collapse, source action and local anatomy separately;
better geometry cannot waive a lost turn, damaged paw or new discontinuity.

No calibrated source camera, world yaw, 3D contacts, animal pose truth, engine
playback or held-out character generalization is available. No TypeSafe service
is involved in differentiable geometry or deterministic gates. Ordered-frame
agent review does not attribute acceptance to the user.

Artifacts: `experiments/out/dog_turn_hop_soft_latent/`. `protocol.json` freezes
inputs, weights' code paths, loss settings, budget and prior rejection evidence.
The worker, preparation, dispatcher and pure differentiable geometry helper are
saved alongside results. Completed results follow; no default promotion or new delivery.


## Completed result — small metric gains, persistent failure

The baseline replay is exactly equal in vertices/faces, and all four sampled
query forwards match their full-mesh counterparts with zero coordinate error.
The gradient preflight passes with norm0.00333223 and frozen model parameters.
Eight updates complete without retries. Final per-frame latent changes are
2.75%,3.06%,3.00%,2.91% of their respective original RMS, all below the5% cap.
All27 other latent tensors retain their original values, dtypes and hashes;
model state hashes are equal before/after and the first16 decoded poses are exact.

| Full-mesh measure | Baseline | Soft guidance |
| --- | ---: | ---: |
| Mean edges over2x rest, neighboring16/18/19 | 7.62% | 6.71% |
| Mean triangles below0.1 rest area, neighboring16/18/19 | 0.548% | 0.457% |
| Mean edges over2x rest, untargeted20–30 | 12.44% | 12.03% |
| Mean collapsed triangles, untargeted20–30 | 1.235% | 1.162% |
| Target17 symmetric surface p95 / opening height | 13.64% | 11.39% |
| Frame18 edge log-strain p95 | 1.341 | 1.170 |

The neighboring extreme-edge fraction drops about12% relatively. These are
geometric descriptors, not perceived-quality or anatomical-accuracy percentages.
The full-mesh surface comparison uses fresh20,000 samples, not the fitting set.
Frame17 is target fitting, not newly recovered truth. Its over2x edge fraction
actually rises8.54%→8.71% despite reduced strain severity and fewer collapsed
triangles. Frame23 collapsed triangles rise0.55%→0.63%. Mean held-ending p95
vertex movement is essentially unchanged/slightly worse (about7.71%→7.73% of
opening height per native step); this is not root-aligned foot jitter.

Codex reviewed all31 tracked poses under both side cameras and the quarter view,
plus the four changed independent poses under all three cameras and a full-size
frame18 source/baseline/candidate layout. Unchanged independent outputs reuse
baseline bytes and prior evidence; no new review is attributed to the user.
All surfaces retain every triangle. These are ordered-frame inspections, not
engine playback. Six MP4s fully decode at native6fps; six GIFs have31frames.

The independent surfaces remain rough, with fragmented facial/limb detail.
Tracked jump17 still folds around the body; landing18 and crouch19 retain broad
stretched sheets connecting distant regions. Those ribbons persist through the
held ending. The modification moves some damaged surface closer to the target
but does not restore recognizable clean anatomy or a usable hop. Both sides
expose the failure. This candidate is rejected for animation quality; it is not
sent to SkinTokens transfer or exported as a game animation.

## What this establishes

Soft geometry objectives can backpropagate through the frozen ActionMesh StageII
decoder and adjust its existing temporal representation without swapping in an
independent latent. The effect extends beyond sampled triangles, but the bounded
trial produces only a modest metric improvement and leaves the visual failure.
It does not prove that a larger update, another loss, a trained model change or
a different representation will succeed. Do not turn this into an unbounded
parameter/iteration sweep. No separate global-heading recovery was added, so
this test cannot claim to solve the earlier orientation bottleneck.

Keep the opt-in experiment and its negative result. Before another GPU run,
define a new hypothesis that addresses the persistent mapping of distant mesh
regions and action fidelity, rather than using lower average strain as a proxy
for correct anatomy. Any future rig-constrained decoder would retain the user's
SkinTokens rig and require its own difficult-pose qualification; it has not been
implemented or tested here.

## Execution and artifacts

One cached A100 session:425.20seconds including startup/retrieval, worker368.86s,
imports187.87s. Eight optimization updates took about78s total. Peak allocated
GPU memory was4.57GB. Two full StageII decodes and four spatial readouts ran;
no Stage0 generation, new StageI denoising, mesh encoding, model-weight training,
SkinTokens prediction, rig fit or TypeSafe call. The pod is verified EXITED.
All23 returned manifest artifacts and frozen inputs pass hashes. Pure local
geometry controls verify rigid invariance, nonzero damage/surface gradients and
per-frame RMS projection. Technical validation remains separate from rejection.

`comparison-tracked-quarter.mp4`/`.gif` show AI source, baseline and candidate.
The other side and independent-shape comparisons, exact latent checkpoints,
optimization history, controls, measurements, visual-review hashes and sealed
workflow record remain in `experiments/out/dog_turn_hop_soft_latent/`.
