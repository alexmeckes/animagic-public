# Dog turning hop: paired-motion Stage I adapter

Completed; adapter rejected as a repair. Novel-motion video reconstruction on the same AI dog
hop. SkinTokens remains the final rig; these are independent diagnostic shapes.

## Changed hypothesis

Precision/attention controls did not repair the temporal shape. Train a small
adapter inside Stage I, freezing all original weights and both decoders. No
post-generation latent fitting or insertion of independently generated poses.

The [ActionMesh supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Sabathier_ActionMesh_Animated_3D_CVPR_2026_supplemental.pdf)
describes canonical point identities across a sequence, frozen 3D encoding,
16-frame flow matching and 1,024 training tokens. This pilot follows those
structural choices, not the original dataset or full training recipe.

## Paired data and limits

Reuse 31 known mesh poses and their side/quarter renders from the camera trial:
the same dog's saved SkinTokens jump with a synthetic turn. It inherits that
fit's limitations; paired geometry is not qualified anatomical/contact truth.
Sample 32,768 points once with fixed triangle IDs/barycentrics, carry them through
every pose, and recompute outward native face normals. Native axis conversion
reflects one axis, so reverse source face winding before computing normals.
Use one canonical random subset and deterministic CPU FPS for 1,024 query IDs.
A single whole-sequence similarity places all poses inside the native cube.
No per-pose registration. Save material identities, normals and transforms.
This smaller point count/FPS implementation differs from the original recipe.

Only side-view images train the adapter. Quarter-camera evaluation shares the
same geometry: a view holdout, not unseen motion. The actual AI hop has no training
targets and is an unlabelled transfer test. No generalization claim.

## Gates and fixed budget

Encode all 31 poses; decode frames 0, 14, 17, 19 and 30 before training. Each must
pass p95 <=2.5%, p99 <=5%, worst populated octant p95 <=4% of opening height and
main-component area >=99.5%. Review all five raw surfaces under fixed cameras.
Any numeric failure or visual regression stops training; no gate relaxation.

Conditional pilot: rank-8 q/v adapters in the final two self/image-attention
blocks and the output projection. Original weights remain frozen. Sixty-four
AdamW updates at 1e-4, gradient norm cap 1, fixed last iterate, no sweep. Alternate
windows 0–15 and 15–30; first 1–3 clean poses; sigma .05–.95; image dropout on
one eighth of updates. Masked additive flow target is clean minus noise.
Local checks cover exact initialization, frozen base, gradients, sign and masking.

Require exact zero-adapter output, finite nonzero gradients, frozen base hashes,
unchanged AI image context and baseline window replay within 1e-5. Evaluate eight
fixed quarter-view noising examples before/after; loss does not approve shapes.
Sample the same AI window 8–23 with the adapter, freeze known frames 8–15, decode
all changed poses 16–23, and preserve other saved latents byte-for-byte. No full
sequence tracking, rig fit or export follows automatically.

One cached A100 worker, 2,700-second cap and 360-second review wait; 31 encodes,
five preflight readouts, at most 64 updates, 16 held-out evaluations, two AI-window
samplings and eight candidate readouts. Retrieve artifacts and stop on completion
or failure. No decoder training, SkinTokens calls, engine or game export.

Artifacts: `experiments/out/dog_predictor_adapter/`. Hash-bound protocol and agent
reviews preserve prior rejection; authorization to test is not output acceptance.

## Preflight correction and bounded resume

The first worker encoded all 31 poses but performed zero training steps. All five
readouts failed the unchanged distance gate (p95 3.06–3.99% of height), despite
coherent connected meshes. Preserve this rejected attempt at
`experiments/out/dog_predictor_adapter_preflight_raw/`.

Inspection found a deterministic coordinate mismatch in the vendored TripoSG
`flash_extract_geometry`: depth9 queries a 504-cell lattice (63,126,252,504), but
maps DiffDMC indices using a 512-cell denominator. Correcting the exported native
coordinates as `(v - lower) * 512/504 + lower` is not a fitted registration. The
standalone helper verifies fractional coordinates at five depths and unequal
bounds. It leaves faces, latents and all model parameters unchanged. No global
production patch or gate relaxation is applied in this experiment.

With this readout-only correction, all five original gates pass (p95 1.086–1.133%
of height). Agent review of all five shapes in three views finds preserved torso,
limbs, ears and tail; known rig-fit anatomical limitations remain. Saved hash-bound
review allows a technical resume using the exact 31 encoded tensors, without
re-encoding. Before any training, that worker must additionally verify extraction
coordinates on an off-center analytic sphere with the actual GPU DiffDMC.

The resume retains the original 64-step training budget and frozen last-iterate
evaluation. AI baseline and candidate use the same original extraction coordinate
convention to isolate the adapter effect. A uniform coordinate correction cannot
repair fragmented anatomy and is not claimed to fix the original AI hop.


## Executed result

The GPU sphere control passed: maximum radius error fell from 0.0365003 to
0.0008533 model units using the analytic lattice correction. The old AI window
replayed exactly (maximum latent difference zero), and the zero-initialized
adapter also preserved output exactly. The technical resume reused all 31 latent
encodes and performed 64 updates on 262,656 trainable adapter parameters. Hashes
confirm all original predictor and spatial decoder weights remained unchanged.
Both GPU sessions were stopped and their artifacts retrieved. The resumed worker
took 590.8 seconds; the original encode-only worker took 161.4 seconds.

Mean fixed-noise quarter-view flow loss decreased from 0.734228 to 0.706539
(3.77%). This is the same known motion from a reserved camera, not a held-out
motion or a direct measure of animation quality. Agent review covered all eight
changed AI shapes (16–23) in opposing side and quarter views, with every returned
triangle retained. Small surface changes do not restore coherent jump limbs;
rough, torn-looking surfaces and detached patches persist, including late poses.
The adapter is rejected as a repair. No StageII tracking, new SkinTokens fitting,
skeletal export, engine playback or default promotion followed.

Technical validation passes for hashes, unchanged surrounding 23 AI latents,
zero/replay controls, frozen weights, bounded training and GPU shutdown. It does
not approve the shapes. Candidate and baseline AI readouts deliberately share the
original coordinate convention; correcting that uniform mapping would not repair
their anatomy.

Keep the coordinate control and paired-data preflight as workflow improvements.
This one-motion, last-two-block adapter is insufficient evidence to tune harder
or promote training defaults. A further predictor-training experiment needs a
broader paired-motion set with genuinely unseen-motion shape evaluations; simply
running this adapter longer is not supported by this result. SkinTokens remains
the intended delivery rig once raw recovery qualifies.
