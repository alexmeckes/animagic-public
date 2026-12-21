# Dog turning hop: fixed-latent decoder control

Completed; rejected as a repair, retained as a diagnostic. Novel-motion reconstruction on the existing dog
turning hop. SkinTokens remains the delivery rig, unchanged by this diagnostic.

## Hypothesis and frozen test

The failed temporal jump and cleaner direct single-image jump both use the
TripoSG spatial VAE. Hold their saved frame-17 latents fixed and compare:

1. Exact replay of both original float16 flash-decoder extractions at depth 9.
2. Default attention processor, float16, same depth-9 adaptive extraction.
3. Default attention processor, float32 with TF32 disabled, same extraction.
4. Default float32, adaptive versus fully queried uniform extraction at the same
   127-cubed lattice, zero level, DiffDMC and coordinate mapping.

The production depth-9 adaptive lattice has 505 samples per axis. The cheaper
127-cubed uniform control can expose gross adaptive artifacts, but cannot rule
out all fine-scale extraction errors at production resolution. It preserves the
upstream index-to-vertex mapping (division by 128 at depth 7) for a matched test;
this shared global scale bias is not an anatomical correction. Precision changes
include rounding of weights, latents and queries, not an isolated weight test.

Stop before interpretation if either original replay fails. Preserve inputs,
model weights within each precision, implementation hashes and processor classes.
No generation, optimization, tracking, rig fitting, training or service judgment
is part of this test. Ten static extractions in one cached A100 session, with an
1800-second worker cap and mandatory retrieval/shutdown. No parameter sweep.

## Review contract

Keep all extracted triangles and detached components. Compare opposing and quarter
views with fixed cameras. Report full-surface displacement, component area and
counts, and matched-point field differences separately from visual anatomy.
A useful repair needs recognizable body/limbs and the jump pose without regression
on the clean control. Fewer components alone cannot qualify the surface.

These are two inferred static shapes, not ground-truth geometry, animation,
a SkinTokens transfer or game export. Original rejection persists. No default
promotion or training run follows automatically from this diagnostic.

Artifacts: `experiments/out/dog_turn_hop_decoder_control/`.

## Execution note

The first startup received HTTP 404 from the agent exec endpoint before the
worker was submitted. The pod stopped after 34.08 seconds; its log and shutdown
receipt are preserved under `startup-attempt1/`. The dispatcher now retries the
read-only preflight request. The subsequent submission uses the same frozen
protocol, worker, inputs and quality budget. This is connection recovery, not
a second quality trial.

The first worker completed both exact shape replays, then failed before its first
standard-attention field query: the upstream `set_topk(False)` method assumes
`flash_processor` has been initialized. The adapter now initializes that state
and then explicitly selects standard attention for actual decoding. It does not
change weights, inputs, sampling settings or the extraction implementation.
The failed worker/protocol and recovered results are preserved in the sibling
`dog_turn_hop_decoder_control_attempt1/` directory. The resumed worker reuses both
verified replay meshes and fields, and runs only the eight remaining extractions.
Actual active processor classes are recorded and checked before interpretation.


## Result

Both original flash16 extractions replay exactly, including all raw vertices and
faces. Switching to standard attention at float16 yields byte-identical mesh
files for both latents and exactly equal values at the 8,192 fixed uniform probe
points. Recorded active processors confirm that the standard path actually ran.

| Pose / method | Nonzero-area components | Largest component area |
| --- | ---: | ---: |
| Temporal, original flash16 | 143 | 97.2366% |
| Temporal, standard16 | 143 | 97.2366% |
| Temporal, standard32 | 147 | 97.2330% |
| Direct, all three methods | 1 | 100% |

Full precision leaves the failed body's rough, perforated surface and ragged
limbs visibly unchanged in practical quality. The clean control remains coherent
and faceted. Float16 versus float32 probe-field mean absolute differences are
0.00327 (temporal) and 0.00454 (direct), with no sign disagreements at the fixed
uniform probes. Those mostly off-surface queries cannot exclude near-surface
numerical differences. Sampled mesh distances have a sampling floor when topology
changes; they are not precise corresponding-vertex movement or ground-truth errors.

## Auxiliary extraction limitation and local follow-up

The raw uniform DiffDMC extraction adds a box around the sampling domain to both
latents. This is a boundary-handling artifact of this auxiliary test, not evidence
that the original decoder predicts a cube. Preserve both raw outputs. Their
component-area/distance measurements include the box and cannot qualify a repair.
This invalidates the intended same-mesher extraction comparison as a clean causal
isolation; it does not invalidate the production-resolution precision controls.

A posthoc CPU diagnostic queries no model again: scikit-image 0.25.2 marching cubes
extracts the zero surface from the two already-saved uniform float32 fields.
No field edit, filtering, component removal, registration or smoothing is applied.
All returned triangles are retained and use the same coordinate convention.
This changes the meshing algorithm, so label it supporting evidence rather than
an isolated adaptive-versus-uniform extraction experiment.

At 127 cubed, adaptive extraction has 96 components / 99.484% main-component area
for the temporal pose; uniform marching cubes has 96 / 99.221%. Both show the
same rough, incomplete-looking dog. The direct control has 4 / 99.593% versus
5 / 99.997%, with coherent body and limbs. Lower resolution itself reduces small
fragments, so these counts must not be compared with depth-9 counts as a repair.
Neither this coarse result nor the single-pose precision control excludes all
possible spatial decoder limitations or production-resolution extraction defects.

## Review, execution and next layer

Reviewed all twelve outputs in six ordered sheets (precision and extraction under
opposing and quarter cameras), plus full-size failed standard32 and exploratory
uniform-field surfaces. Production comparisons retain the prior fixed cameras.
The extraction comparison uses a shared 1.8-times-wider orthographic camera for
all methods/poses to retain the raw domain boxes without clipping; the initial
clipping assertion exposed that need. No per-pose alignment or component hiding.
These are static inspections, not animation or engine playback.

Two exact replays ran in the first worker. The repaired worker reused them and
ran eight remaining GPU extractions; local CPU marching cubes added two diagnostic
meshes. No generation, denoising, optimization, training, tracking, SkinTokens
prediction, rig fitting or export ran. All 27 remote manifest artifacts were
retrieved and verified. Input hashes, frozen weights per precision, processor
classes, finite geometry and all rendered bounds passed the integrity validator.
Numeric integrity is separate from the rejected repair result.

The startup-only session lasted 34.08 seconds; the first worker session 339.85
seconds; the resumed worker session 355.51 seconds, totaling about 12.16 minutes.
The resumed worker spent 206.74 seconds on imports. All ten GPU extractions together
took about 89 seconds; the two local CPU extractions took about 0.15 seconds.
Every session ended with recorded EXITED status. Operational failures, original
workers/protocols and recovery artifacts remain saved.

Inference: the same spatial decoder can decode a clean jump, and neither standard
attention nor full precision repairs the bad temporal latent. This strengthens the
case for improving temporal shape prediction/conditioning before further tracking
or SkinTokens fitting. It does not identify a specific predictor bug or prove that
fine-tuning will work. A future training trial needs known-motion paired geometry,
a frozen decoder, held-out motion evidence and its own bounded protocol. No training
or default promotion is started by this diagnostic.
