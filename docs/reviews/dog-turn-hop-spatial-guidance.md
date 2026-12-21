# Dog turning hop: direct guidance through the spatial decoder

Rejected after shape review; mesh tracking was not run. This continues novel-motion reconstruction on the same
AI beagle turning hop. SkinTokens remains the final delivery rig; the present
outputs are independent diagnostic shapes and, only after review, tracked meshes.
Prior rejected motions remain rejected. No new source video, rig, skin, model
training, engine export or TypeSafe service is part of this test.

## Why this differs

The preceding soft-latent trial fit through the temporal mesh-tracking decoder.
It did not directly optimize independent shape readouts and left severe ribbons.
Here four original overlap StageI latents16–19 are adjusted through the frozen
spatial VAE. Each shape is guided by the cleaner direct single-image reconstruction
of its own source frame. Teacher latents are queried only as implicit shape fields;
they never replace the original temporal tokens or become tracking anchors.

## Coordinate and uncertainty contract

Reuse the already recorded frame17 similarity. For16/18/19 use the same deterministic
40-step70%-trimmed similarity fit to the corresponding imperfect baseline shape.
Stop preparation for scale outside0.5–2, rotation above45degrees, or aligned used
surface vertices outside the decoder domain. These broad preflight bounds exclude
gross mismatches, not prove correct alignment. Save raw source hashes, transforms,
aligned surfaces and initial discrepancies. Removing unused grid vertices does
not remove triangles or filter detached surface components.

Every target includes model-inferred hidden anatomy. No calibrated projection,
world orientation, anatomical correspondences or true3D supervision is claimed.
The teacher field is evaluated at inverse-transformed coordinates. This retains
its surface under the saved similarity without assuming its logits are metric
signed distance. The whole teacher is an uncertain shape prior, not visible-only
evidence or an automated source-quality approval.

## Fixed trial

Original overlap checkpoint, frozen float16 spatial VAE and original topology.
Optimize four frames independently for24 Adam updates each, learning rate0.01 on
RMS-normalized latent deltas, capped at10% of each original latent RMS. Fit mean
Bernoulli KL of implicit-field logits plus0.01 latent-delta squared. Retain the
fixed last iterate; do not select by appearance or sweep weights. This changes
the objective, number of targets and budget relative to the earlier experiment;
it is a method-bundle test, not an isolated loss ablation.

Freeze surface/near-surface samples on the aligned prior, samples near the old
surface and uniform bounding-box queries. Query coordinates outside either model's
native cube are withheld. A separate random query set measures field agreement;
full extracted surfaces use independent20,000-point geometric evaluation. All
four fitted frames have targets, so improvements are fitting results, not newly
recovered unseen poses. No temporal smoothing or StageI denoising rerun occurs.

Require exact baseline17 extraction, public/cached decoder-query agreement within
1e-5, finite nonzero input gradients and unchanged model weights. All27 other
latent tensors remain unchanged in values, dtypes and bytes. Explicitly disable
query-dependent top-k for differentiable field calls; baseline/candidate final
extractions use the unchanged upstream flash extraction procedure.

## Review before tracking

Retrieve four candidate shapes and metrics while the worker waits up to360seconds.
Review source, baseline, aligned prior and candidate under fixed opposing and
quarter cameras. The numeric diagnostic gate requires all four full-surface p95
distances to improve and no largest-component area fraction loss above one
percentage point. A visual regression can still reject tracking. A passing fit
is acceptance for a diagnostic only, not anatomical or animation qualification.

Only after a hash-bound agent decision may the worker replay the baseline StageII
and decode the complete candidate sequence with unchanged stride8 and original
anchor topology. Compare all31 native poses; first16 must be exact. Outside latent
frames remain fixed but their tracked meshes can change through shared context.
Judge source action, paws, sheet-like deformation, transitions and ending separately.

One cached A100 session,2400second worker cap,96 optimizer updates, four candidate
shape extractions plus one baseline extraction, and at most two full StageII
sequence decodes. Retrieve manifest files and verify shutdown even on failure.
No gate relaxation or quality retry. Numeric integrity does not approve motion.

Artifacts: `experiments/out/dog_turn_hop_spatial_guidance/`. Protocol, fixed inputs,
source snapshots, shape fits, review decisions, comparisons and final assessment
remain alongside the executed code.


## Result: reject before tracking

All execution controls passed: exact baseline shape replay, public/cached field
agreement, finite nonzero gradients, frozen decoder weights and unchanged bytes
for the other 27 latent frames. Each optimized frame reached the fixed 10% RMS
change cap after 24 updates. This confirms execution, not output quality.

| Frame | Surface p95 / target height, old → new | Largest component area, old → new | Components, old → new |
| --- | --- | --- | --- |
| 16 | 0.07825 → 0.07563 | 98.78% → 97.53% | 62 → 255 |
| 17 | 0.10228 → 0.10107 | 97.24% → 95.30% | 143 → 322 |
| 18 | 0.18064 → 0.18118 | 97.97% → 96.27% | 109 → 292 |
| 19 | 0.16410 → 0.16485 | 98.32% → 96.20% | 107 → 449 |

Every adjusted shape fails the component-area gate; frames 18 and 19 also fail
p95 improvement. Separate-query field KL decreased in all four frames
(1.151 → 0.797, 0.850 → 0.527, 1.530 → 1.080, 1.171 → 0.760), while the extracted
surfaces remained rough and fragmented. Three-view review showed perforated
bodies and ragged limbs without a useful pose repair. Targets themselves are
inferred priors, so even stronger target agreement would need source review.

A hash-bound agent rejection was delivered to the waiting worker. StageII ran
zero times. No SkinTokens prediction, rig fitting or game export occurred.
The A100 session lasted 580.51 seconds, including 221.94 seconds of imports,
5.74 seconds of optimizer updates, extraction, review, retrieval and shutdown.
All remote manifest files were retrieved and verified; the pod is EXITED.
The independent-shape comparisons contain all 31 poses at native 6 fps, without
interpolation. They are diagnostic shape sequences, not rigged animations.

The bounded test does not show that stronger latent fitting cannot work. It shows
that this query-loss objective and budget can improve field agreement without
repairing the surface. Do not promote it or simply increase iterations. Keep
extracted-surface coherence as a gate before tracking; any follow-up needs a
separate hypothesis addressing why the surface remains fragmented. The existing
SkinTokens rig remains the required final delivery representation.
