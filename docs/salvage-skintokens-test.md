# Controlled SkinTokens deckhand test

This experiment uses the learned rigging/GPU path on the same Salvage deckhand
as the direct-run control. It does not reuse the manually declared 23-bone rig.
The motion path is direct transfer of the saved Soldier Run; no generated video,
tracking or reconstruction is involved.

## Frozen protocol

- Input: `runs/salvage-pear/source_decimated.glb`, SHA-256
  `3ff3a5afc228df38d11ffc68c65bc05f26fe67dbf30f30bce44375f0ba330bd0`.
  This is the existing prepared surface, not a new generated character.
- One SkinTokens prediction, seed 20260911; skeleton conditioning disabled.
  Upstream `run_rig` explicitly removes skeleton tokens/mask in this mode.
- Save the raw prediction, dense raw and voxel-postprocessed weights, environment,
  checkpoint hashes, and raw/post × native/transfer GLBs.
- Inspect predicted joint placement before declaring one semantic map.
- Freeze that generated skeleton, anatomical correspondence, saved running action,
  independent articulation poses and geometry-selected regions across weights.
- Compare raw dense, raw top-four, postprocessed dense and postprocessed top-four.
  Verify vertex rows by joint-derived alignment and triangle incidence before
  comparing weights. Report native and transferred exporter differences separately.
- Do not promote defaults or replace the accepted action control from one trial.

Artifacts: `experiments/out/salvage_skintokens/`. The experiment runner now accepts
explicit source/output/remote paths and a seed; existing goat artifacts are kept.

## Infrastructure evidence

The first GPU attempt resumed the existing A100 pod but its Blender Python service
spent more than ten minutes importing dependencies from persistent storage. The
launcher exited with curl code 7 before model inference; no prediction marker or
saved raw prediction was produced. The runner stopped the pod.

One infrastructure-only retry is allowed after verifying this exact failure and
absence of prediction artifacts. It retains the original seed/input and records the
previous job. The service startup allowance is 25 minutes. This is not quality-based
resampling. The pod is stopped on success or failure.

The completed quality results below remain diagnostic; neither setup success
nor passing software tests establishes a usable character bind.

## Completed result

One prediction completed on the existing NVIDIA A100 80 GB pod. Upstream commit
`273b691d35989d71cd17ff2895fdc735097b92d1` and checkpoint SHA-256
`f4e4706a11cfb520cdde65156a0358545e4fbf8f36237aca01ea5e79d5cb5692`
match the previous goat experiment. The successful attempt took 1,276 seconds,
mostly startup; the model's one-item prediction/export loop reported 85.8 seconds.
The pod's final status is **EXITED**. The first timeout and an intervening transient
proxy failure remain documented; neither produced another model prediction.

The predicted rig has 52 joints. Codex inspected front/side joint plots and
hierarchy: a plausible, nearly symmetric humanoid structure with hips, knees,
ankles, shoulders, elbows, wrists and fingers. This is inspection, not certified
joint placement. The explicit mapping is saved in
[`profiles/salvage-skintokens-semantics.json`](../profiles/salvage-skintokens-semantics.json).
Only semantic labels change in the retarget adapter; no joints move and no bones
are reparented. Finger joints inherit hand motion in this trial.

The raw dense arrays are decoder values, not normalized binding weights: row sums
range from 0.2073 to 1.9729. Dense evaluation normalizes rows first, as binding
requires; top-four export also normalizes. This is a comparison requirement, not
evidence that the existing exporter leaves weights unnormalized. Original raw
arrays remain unchanged.

The source contains 9,706 vertices and 9,862 triangles. Native exports contain
28,461 vertices; transferred exports contain 9,707. A joint-derived similarity
transform followed by unique geometric triangle/corner matching establishes a
bijection over every triangle and coverage of every source vertex. This resolves
seam copies without guessing from nearest position. Both native and transferred
raw exports match directly compressed raw weights to below 9e-8.

## Fixed-motion results

All rows below use the same generated skeleton, source action, 85 samples at
60 fps (two 0.7-second cycles plus exact closure), 21 independent articulation
poses, and geometry-selected regions. Values are diagnostic edge-length strain;
short edges can inflate maxima, so the 95th percentile of per-edge peaks and
visual evidence are retained too. These are not percentages of damaged vertices.

| Weights | Run maximum strain | Run p95 edge-peak strain | Independent-pose maximum strain |
| --- | ---: | ---: | ---: |
| Normalized raw dense | 311.58% | 39.22% | 154.65% |
| Raw top four | 398.50% | 39.54% | 155.85% |
| Voxel postprocess dense | 574.52% | 37.87% | 317.12% |
| Voxel postprocess top four, verified transfer | 575.48% | 37.95% | 316.76% |
| Actual upstream postprocess + transfer weights | 2,019.09% | 47.22% | 922.56% |

**Compression has localized consequences.** On the fixed left-boot region, peak
strain increases from 108.00% with dense raw weights to 398.50% with four weights.
The maximum raw compression vertex displacement is 0.610% of the rest diagonal;
the p95 displacement is only 0.0094%. Up to 13.34% of normalized weight mass is
discarded at a vertex. Thus a small overall change hides an important local
regression. Keeping dense weights does not solve the already-failing bind.
This experiment does **not** vary the learned token representation or token budget;
export influence count is a separate variable.

**Ordinary voxel postprocessing breaks surface continuity before export.** Raw
weights agree exactly across all 3,299 edge-supported seam groups. Postprocessed
dense weights disagree by more than one percentage point in 758 groups and allow
separation of 8.22% of the rest diagonal during the frozen run. Dense postprocessing
already has this defect, so four-weight truncation cannot explain it.

**Transfer introduces a second, identifiable error.** The native postprocessed
export matches direct top-four weights within 1.05e-7, while transferred weights
can differ by 99.63 percentage points. All 873 source rows changed by more than
one percentage point match a *different coincident source copy's* weights within
9e-8. The transfer collapses seam disagreement but produces worse internal
stretching: its worst edge is near the crotch. Zero seam separation alone would
therefore give a misleading impression of improvement.

The new experimental correspondence helper proves triangle/corner identity and
rejects merged ambiguous seam rows or changed geometry. Using that mapping in the
weight-only export avoids the transfer error on this character. It does not repair
postprocessing or establish a generic semantic mapping for arbitrary meshes.

## Actual exports and review

The first animated exports split one more vertex and failed direct roundtrip
correspondence. Their files/reports remain under each variant's `animation/`.
Applying the existing neutral-mesh-payload preservation helper creates final
candidates under `animation/retained_mesh/`. Both reimport correctly: maximum
roundtrip errors are 0.00006005% and 0.00006088% of the rest diagonal. Original
4,096 × 4,096 texture pixels are identical. The actual exported animations were
rendered from two fixed cameras; preview videos omit only the duplicate closure
key. Numerical time origin and closure checks pass; acceleration still fails.

Codex reviewed both-side running sheets and independent bend/landing probes.
The raw bind reads as running but retains deformation/pinching, including boots.
Postprocessed output shows visible clothing/shoulder tears and further pinching.
**Both remain rejected for deformation.** No final user acceptance, engine test,
subframe check, full contact qualification, or cross-character generalization is
claimed. The earlier manually rigged animation's user feedback does not approve
these new artifacts.

Local evidence:

- `experiments/out/salvage_skintokens/evaluation.json`: four paired controls.
- `post_transfer_control/evaluation.json` and `transfer_copy_audit.json`: actual
  transfer failure and same-position copy attribution.
- `textured_comparison.mp4`: actual final GLBs, raw above postprocessed, two sides;
  both use four weights and verified transfer.
- `comparison.mp4`: shaded dense/four comparisons; not engine playback.
- `completion.json`: hashes, texture checks, review limits and stopped GPU status.
- `raw_four/animation/retained_mesh/animated.glb` and equivalent `post_four/`:
  textured diagnostic assets.

## Workflow changes supported by this test

1. Preserve normalized dense binding as a control, while retaining untouched
   decoder outputs and normalization metadata.
2. Carry triangle/corner identity through skin transfer. Nearest position cannot
   disambiguate UV/normal seam copies after processing gives them different weights.
3. Evaluate seam-aware processing on a separate rigging surface, mapping back to
   untouched render geometry. Ordinary voxel postprocessing remains opt-in;
   this trial did not rerun the goat's seam-aware processor on the deckhand.
4. Judge influence reduction with local motion/probe deformation, not only weight
   mass or whole-mesh averages. A future bounded four/eight/dense comparison can
   reuse this prediction; the token budget remains a separate research question.
5. Keep seam continuity, full-region deformation and export fidelity as separate
   checks. Passing one must not hide a regression in another.
6. Make GPU dependencies quick to start and save durable job outcomes. The runner
   now records terminal status and permits one verified pre-inference startup retry.

No production model, skinning or postprocess default was promoted. Regression
coverage includes unknown-job/resampling guards and triangle-based seam-copy
correspondence. The full 141-test suite passed, followed by all seven targeted correspondence/
resume tests after adding the completed-directory input guard (142 tests total).
