# Conditioned SkinTokens: pose-aware four-weight compression

This is a partial improvement, still rejected for deformation. It reuses the
single saved [conditioned prediction](salvage-skintokens-conditioned.md). No GPU
prediction, model change, smoothing, skeleton edit, or motion refit was performed.

The one hypothesis is that the existing pose-fidelity compressor preserves dense
binding better than choosing the four largest weights. The 22-joint decoded rig,
source run, geometric comparison regions and 21 independent challenge poses are
frozen. Calibration uses 133 separate generic poses: neutral and each joint rotated
independently by +/-20 degrees around each axis. The codec enumerates supports of
up to four of the eight largest influences, fits nonnegative normalized weights,
and keeps exact seam groups together. It does not train on the evaluated run or
challenge poses. The previous 52-bone trial remains a separate regression case;
its independent-pose regression is not superseded by this result.

| Binding | Run peak edge strain | Independent-pose peak | Run p95 edge peak |
|---|---:|---:|---:|
| Saved conditioned dense | 234.99% | 106.06% | 41.17% |
| Largest four weights | 812.43% | 364.02% | 42.01% |
| Pose-aware four weights | 445.49% | 257.11% | 42.06% |

These are edge-length changes, not percentages of damaged vertices. The new
codec reduces the worst run strain by 45.2% relative to truncation, but remains
far from dense fidelity. Run RMS vertex displacement from dense decreases from
0.06310% to 0.04885% of mesh diagonal; challenge-pose RMS decreases from 0.01977%
to 0.01463%. Maximum challenge displacement stays at 0.94606% diagonal. A lower
average fitting error does not prevent large local deformation errors.

The new worst run edge is 3245–3246 in the crotch/right-leg region at frame 44;
the worst challenge edge is 3260–8075 at pose 12. Crotch run p95 remains 116.45%,
above dense's 94.14%. Head-mask run peak rises from 83.78% to 85.06%, and both boot
peaks rise slightly. The head mask is geometric and includes some high arm
vertices. These regressions prevent promotion despite the improved global maxima.

The textured four-weight GLB was exported, reimported and rendered from the same
two fixed cameras. Export roundtrip peak error is 0.00004664% of mesh diagonal,
below the existing 0.01% threshold. Original geometry, UVs, normals, indices,
material definitions and neutral embedded image bytes are preserved. The actual
animation still fails acceleration and inferred limb-region strain checks.
Passing serialization does not qualify the underlying bind or motion.

Codex reviewed six sampled run frames from each camera and nine independent
two-sided pose-sheet samples. The whole-character visual difference is subtle;
lower-body distortion remains. No continuous-playback, engine, subframe,
self-intersection or generalization acceptance is claimed. User rejection remains
in force. Hash-bound artifacts and review are in
`experiments/out/salvage_skintokens_conditioned/conditioned_fit4/completion.json`.

The output GLB is
`conditioned_fit4/animation/retained_mesh/animated.glb`; the actual-GLB comparison
is `experiments/out/salvage_skintokens_conditioned/compression_comparison.mp4`.
The dense comparator is evaluated with full-weight LBS, not delivered as a dense
skeletal GLB.

Reproduce locally from the saved trial:

```sh
.venv/bin/python -m experiments.compress_skintokens_conditioned
.venv/bin/python -c "from experiments.export_skintokens_conditioned import export_one; export_one('conditioned_fit4')"
```

The next codec hypothesis should address changes between neighboring vertices,
not just independent per-vertex displacement. Inspect the worst edges' competing
supports, then test a surface-coupled constraint with the same held-out evidence.
Do not hide this loss by editing the motion, repeatedly sampling SkinTokens, or
assuming a target engine supports additional influences.
