# SkinTokens with the deckhand's supplied skeleton

**The conditioning path works, but the resulting bind is not production-ready.**
One actual GPU prediction used the declared skeleton from the direct-run work.
The raw dense result reduces worst strain relative to the existing heat bind on
the same returned skeleton, while several regional/p95 measures regress. Ordinary
four-weight compression introduces a large additional crotch defect. The upstream
transfer step fails after inference; saved prediction artifacts allow local recovery
without another prediction.

## Inputs and stage placement

Input: `experiments/out/salvage_direct_run/heat_islands/rigged.glb`, SHA-256
`33765bba7fe31c010d89cb05125691f3104d759698b8c60e38892b5741c87e3e`.
This is the same 9,706-vertex, 9,862-triangle deckhand surface, with 23 declared
bones. Triangle/corner correspondence to the previous learned-rig experiment is
verified, with maximum position difference 2.52e-7 model units. No new model,
remeshing, decimation, video or tracking request is used. The existing heat skin
is an unqualified comparison, not ground truth.

The supplied skeleton also underlies the later anatomical-binding variant; their
joint positions differ only by export rounding, at most 1.79e-7 units. It was
useful for the direct action's appearance, but that success did not certify every
joint or skin region.

This changes **the input to neural generation**, unlike the previous seam and
smoothing tests. Seed 20260911, checkpoint SHA-256
`f4e4706a11cfb520cdde65156a0358545e4fbf8f36237aca01ea5e79d5cb5692`, clean upstream
commit `273b691d35989d71cd17ff2895fdc735097b92d1`. Generation settings match the
previous experiment: top-k 5, top-p .95, temperature 1, repetition penalty 2,
10 beams, one returned sequence. No voxel processing or smoothing.

The wrapper records the actual arguments entering both `predict_step` and
`generate`, rather than trusting a command-line flag. Inference receives mesh
positions/normals and the skeleton prefix; existing skin weights are not supplied
as generation targets. The pinned prediction transform samples 54,000 shape points.
Existing weights do affect skeleton trimming, which is recorded explicitly.

## What happened to the supplied skeleton

- Preprocessing removes only `Root`, an unused non-deforming control. All 22
  deforming joints remain, with the surviving hierarchy preserved.
- The transformed pre-token joints agree with the original joints to 1.04e-7
  model units after registration.
- The 85-token skeleton prefix reaches the actual generation call unchanged.
- The returned joints and parents match the decoded prefix exactly. There is one
  `predict_step` call and one `generate` call.
- Tokenization itself shifts joints by up to about 0.00599 model units, or
  **0.439% of the mesh diagonal**. Thus preserving the tokenized skeleton does
  not mean preserving the exact original rest matrices.

The original raw prediction is retained; its rows sum to 0.5606–1.3765 before
normalization. Dense LBS normalizes rows, as in the previous trial. Four exported
influences are a separate representation decision from the learned token count.

## Export failure and recovery

The GPU job runs for about 19 minutes, dominated by cold runtime startup. It
completes prediction and native export, then fails in upstream `transfer_rigging`:
`bpy.data.objects[armature_name]` raises a `KeyError` for `Deckhand_Humanoid`.
The relevant code assumes an armature data name can be used as an object name.
The failed job and log remain in the experiment directory.

The original runner stops the pod on failure. A read-only retrieval resumes the
same pod briefly to download the already-saved arrays, conditioning evidence,
trusted local-produced prediction pickle and native GLB, then stops it again.
It submits no model job. `prediction_complete.json` describes the completed
prediction separately from the failed remote transfer.

Local recovery establishes a similarity between the saved source rows and the
original surface, then verifies every triangle/corner. It constructs the **decoded
22-joint output skeleton** on the original textured mesh and assigns the saved
weights by verified row identity. It does not use nearest-position weight transfer,
heat binding or a smoothing repair. Original source files remain unchanged.

`local_transfer.glb` is this explicit recovery; it is not mislabeled as a successful
upstream transfer. `recovery_protocol.json` records the necessary evaluator path
change and a corrected missing-path setup error before any metrics were computed.
The initial evaluation script and executed remote/runner scripts are preserved.

## Fixed comparison

The learned and existing weights use the same returned skeleton, geometry,
retargeted source action, floor registration, 85 samples at 60 fps, 0.7-second
cadence, regions and 21 independent poses. No motion optimization runs. The source
is the saved Soldier Run. The former 52-joint result is context, not a paired
same-skeleton control. Frozen geometric regions are not certified segmentation;
the earlier height-based head mask still includes some high arm vertices.

Strain is edge-length change, not the fraction of the character damaged.

| Weights on the conditioned skeleton | Run peak | Run p95 edge peak | Independent-pose peak | Left boot run peak | Right boot run peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Existing heat binding | 873.90% | 36.03% | 384.46% | 50.98% | 51.81% |
| New normalized dense binding | 234.99% | 41.17% | 106.06% | 58.83% | 87.13% |
| New ordinary top-four binding | 812.43% | 42.01% | 364.02% | 58.83% | 87.10% |

Existing heat weights already contain at most four influences, so their dense and
four-weight controls agree. An additional audit retains the later anatomical
binding as a separate control on the same decoded skeleton: run peak 957.19%,
independent peak 337.20%. It is not the original reviewed animation, because this
comparison uses the returned quantized skeleton and its common retargeted motion.

The new dense bind reduces the largest crotch defects, but dense crotch peak still
reaches 205.82%. Running arm peak worsens from 78.65% to 92.06%; arms' run p95
worsens from 21.95% to 27.66%. Both boot regions also regress relative to the heat
control. A lower global maximum is not an across-the-board improvement.

Top-four compression discards up to **20.49%** of a vertex's dense weight mass.
The new maximum is a crotch edge, rows 512–5268. Compression alone changes a posed
vertex by up to 1.357% of the diagonal in the run and 0.946% in independent poses.
All 3,299 tested seam groups remain coupled through both tests, so continuity alone
would miss this damage.

For context, the previous unconditional 52-joint prediction had raw dense run and
probe peaks of 311.58%/154.65%; its four-weight result had 398.50%/155.85% peaks.
The supplied-skeleton trial improves those dense maxima but worsens the compressed
maxima. The different skeletons prevent treating this as a pure weight-only causal
comparison. One character/seed does not establish generalization.

## Review and workflow changes

Both actual textured four-weight GLBs are reimported, pass roundtrip comparison
below 0.000045% diagonal, and retain source texture pixels. Acceleration and both
boot strain gates fail. Two fixed-camera videos and sampled contact sheets show
clearer clothing attachment in parts of the learned result, while lower-body
pinching and numerical regressions remain. Untextured LBS previews separately
show dense and four-weight variants; they are not dense skeletal GLB exports.

Codex inspects six running samples from both views and nine independent poses.
This is sampled visual review, not continuous playback, engine, subframe or
self-intersection certification. No user acceptance is inferred. Both candidates
remain rejected for deformation; no production default changes.

The experimental runner now downloads existing prediction artifacts before
stopping after a downstream failure. A recovered, hash-verified prediction is
reused without starting the GPU; a changed input, tampered artifact or failed
conditioning check is rejected. Local tests cover these paths, seam/corner
identity and skeleton drift/reparenting. **156 tests pass.** These tests validate
the code's checks, not the character's deformation quality.

The next workflow priorities are:

1. Preserve original skeleton identity and explicitly account for tokenization
   drift; do not silently substitute new rest transforms.
2. Keep raw prediction and dense articulation results inside the rigging job's
   outputs, even when export fails.
3. Qualify compression separately, by region and independent pose. Test a
   representation/compressor that preserves needed influences before accepting
   four-weight delivery; the earlier fitted compressor also had regressions.
4. Replace name assumptions and nearest-copy transfer with verified skeleton and
   surface correspondence. The local recovery is tested here; upstream transfer
   itself has not been patched or revalidated.

Input cleaning, joint-aware simplification and using a clean proxy **during
inference** remain separate, untested hypotheses. This trial tests supplied
skeleton conditioning only.

## Artifacts and reproduction

Root: `experiments/out/salvage_skintokens_conditioned/`.

- `input_audit.json`, `evaluation_plan.json`, `environment.json`: frozen inputs.
- `conditioning.json`, `conditioning_tokens.npz`, `conditioned_input.npz`:
  actual model-boundary evidence.
- `prediction_raw.npz`, `raw_native.glb`: saved learned output.
- `local_transfer.glb`, `local_transfer.blend`, `local_transfer.json`: local recovery.
- `evaluation.json`, `additional_controls.json`: benefits and regressions.
- `comparison.mp4`: actual exported, textured existing/new four-weight comparison.
- `dense_review/comparison.mp4`: untextured dense/four LBS diagnostic.
- `conditioned_top4/animation/retained_mesh/animated.glb`: diagnostic output.
- `completion.json`: hashes, review and final stopped-pod evidence.

The source runner reuses the recovered result without a new GPU call:

```sh
.venv/bin/python -m experiments.exp_skintokens_conditioned
.venv/bin/python -m experiments.recover_skintokens_conditioned
.venv/bin/python -m experiments.evaluate_skintokens_conditioned
.venv/bin/python -m experiments.audit_conditioned_controls
.venv/bin/python -m experiments.export_skintokens_conditioned
.venv/bin/python -m experiments.review_skintokens_conditioned
.venv/bin/python -m experiments.render_conditioned_dense
.venv/bin/python -m pytest -q
```
