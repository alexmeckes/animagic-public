# Salvage goofy fall: R-DMesh GPU motion run

One bounded 3D reconstruction of the same five-second fall, on the same saved
conditioned SkinTokens character. The previous CoTracker/local-IK output is an
immutable rejected baseline. This run changes the motion source to R-DMesh;
it does not generate another video, rerig the character, fit new skin weights,
or run another CoTracker pass.

Path: saved video -> 64-frame input -> background removal -> GPU R-DMesh ->
raw surface preservation and correspondence audit -> shared rest anchoring and
skeletal fit -> routing/export -> separate raw/skeletal review. A vertex-cache
result is not proof that a reusable skeleton animation succeeded.

Hypothesis: inferred full 3D surface motion gives more plausible body support and
far-arm behavior than the single-view tracked fit. R-DMesh supplies an inferred
prior, not independent 3D truth. Known bind qualification failures remain visible.

Runner: `experiments/salvage_goofy_fall_rdmesh.py`. Output:
`experiments/out/salvage_goofy_fall_rdmesh/`. Its isolated `runs/` manifest references
the identical neutral asset and preserves the previous run's files and reviews.

GPU budget: one motion prediction; existing pod only; 35-minute GPU section,
shutdown before local fitting. No main-model installation/download or environment
rebuild. The first preflight stopped before inference because the U2Net segmentation
checkpoint was absent. That attempt is preserved under `attempt_01_preflight/`.
The 176 MB checkpoint was fetched locally from the official rembg release, checked
against its official MD5 and recorded with SHA-256 before upload. The dependency
repair does not change source, rig, seed or motion settings.

Result (2026-09-11): GPU execution completed; animation **rejected by agent**.
One R-DMesh prediction ran in 322.2 seconds including remote matting/load/export;
the complete successful GPU section took 401.7 seconds. Pod `9863e71m70hkst`
finished `EXITED` before local fitting/review. The NumPy/bpy audio initialization
warning was nonfatal: inference and GLB export completed without an environment
rebuild or repeat prediction. Job logs and executed code are retained.

The raw surface misses the action. At 2.4 seconds the source lies on its belly,
but R-DMesh remains largely upright with one arm raised. This persists through
the finish, in both views. The previous tracking result pitches farther toward
the intended fall, although that baseline remains rejected too. This test does
not support the hypothesis that R-DMesh improves this source's support/far arm.

| Evidence | Result |
| --- | --- |
| Raw correspondence | Original triangle coverage preserved; 9,725 raw render rows map to 9,709 rig rows. All coincident trajectory ties agree throughout the clip. |
| Rest anchoring | Peak change only 0.0143% of rest diagonal; cannot explain the missed fall. |
| Skeleton fit | Mean surface residual 7.698% of rest diagonal. Part-rigidity p95 5.247% exceeds the 3% route threshold; pipeline selects vertex cache. |
| Ground | Raw peak penetration 0.664% of rest diagonal; fitted skeletal output 10.002%, using the original rest-floor assumption. |
| Skeletal deformation | Peak foot-region edge strain 440.6% left, 614.7% right; rig remains unqualified. |
| One-shot finish | Final-second peak speed raw 4.578%, fitted 4.882% diagonal/sec; both fail the 1% settled-end threshold and the intended prone finish. |
| Export fidelity | Skeletal peak roundtrip error 0.000113% diagonal. Raw/anchored morph exports below 0.000005% after independently verifying split-row surface correspondence. |

The stock morph checker flags incompatible vertex counts after Blender creates
additional render rows. Its original reports remain unchanged; supplemental
`review/morph_roundtrip.json` verifies triangle coverage, full-clip equivalence
of coincident trajectories and actual reimported motion. This is export-fidelity
evidence only, not a deformation or animation acceptance.

Artifacts under the output directory:

- `recon/rdmesh.glb`: immutable native GPU output, saved before local processing.
- `review/comparison_side_high.mp4`, `comparison_opposite.mp4`,
  `comparison_slow.mp4`: source / previous tracking / raw R-DMesh / skeletal fit.
- `review/raw/`, `anchored/`, `skeletal/`: separate actual exports and both views.
- `review/artifacts.json`, `checks.json`, `stage_differences.json`: hash-bound
  agent decisions, numeric checks and stage comparison.
- `completion.json`, `execution_receipt.json`, `pod_final.json`: services and
  shutdown evidence. Existing source acceptance is agent-only; motion,
  deformation, ending and visual decisions are rejected; engine unchecked.

The comparison uses shared fixed cameras. The five-second interval has 121
pipeline samples at 24 fps; the source has 120 frames. The last baseline sample
is held for the comparison endpoint. Rendered frames from both views were
inspected; normal/half-speed videos are retained. No engine, subframe or
generalization acceptance is claimed.

Learning: preserve and review raw GPU motion before rig fitting. This failure
already exists there; a SkinTokens weight repair cannot supply the missing fall.
Next investigate the model's video conditioning, mask/framing and coordinate
assumptions. Those are hypotheses, not established causes. Avoid another neural
sample or binding optimization until that investigation selects a bounded test.
No shared solver defaults changed. Resume saved stages with `gpu` or `local`;
the amended immutable protocol deliberately differs from the original preflight.

Follow-up: the [conditioning/orientation audit](salvage-rdmesh-conditioning-audit.md)
retrieves the exact remote inputs and confirms that the fall survives matting and
sampling. It identifies limited hand clipping, no obvious axis-conversion bug,
and an unqualified `--no_jump` override. A framing candidate and a separate
rectification test plan are saved; no new inference ran and this result remains
rejected.
