# Experiment scripts

For new work, follow the [animation workflow](../docs/animation-workflow.md) and
start or update a [review record](../docs/templates/animation-review.md). Freeze
the baseline, name a bounded hypothesis, record regressions and keep technical
results separate from visual acceptance. Case-specific constants are not shared
solver defaults. Current direction: [two workflow paths](../docs/workflow-paths.md).
Latest Salvage evidence: [direct 3D run](../docs/salvage-direct-run.md) and
[review record](../docs/reviews/salvage-running-contacts.md). Direct transfer used
local Blender skinning and explicit landmarks; it did not use SkinTokens or the
remote GPU pipeline. The resulting rig still fails qualification.

Scripts, profiles, tests and written results are versioned. Generated assets,
source motion caches and rendered evidence under `experiments/out/` and `runs/`
remain local/ignored. Links into those directories in experiment reports require
the original local artifacts; a fresh clone does not include them. These scripts
are retained experiment records and often assume existing intermediate outputs;
they are not all standalone or portable entry points.

The original measurement scripts behind the numbers in the main README, kept as they were run (2026-09-08). Those scripts assume the
fox character is prepared (`animagic prepare fox assets/fox.glb --keep-rig`) and the RunPod backend is up. Outputs
go to `experiments/out/` and `runs/fox/validate/`.

| script | what it measures |
|---|---|
| `exp_driver.py <Walk|Run>` | trackability round on the ground truth (side camera): solver variants, stabilized crop, tracking texture, slow motion |
| `exp_crop.py <Walk|Run>` | stabilized-crop re-run after the float32 fix |
| `exp_zoom.py <Walk|Run>` | plain vs crop tracking with the character at real-clip size (`--zoom 0.6`) |
| `exp_gait.py <Walk|Run>` | gait-structure round: side vs elevated side with the complementary palette, safe seeding, colour filter, duplicate rejection and clean-up; reports left/right phase |
| `exp_readability.py '<json variants>' Walk` | texture/framing/view variants (cell pattern, unlit, tighter framing, frontal view) |
| `split_view.py [omni|h3]` | split-screen two-view experiment: seed, generate, split, track both panels, single vs joint solve, sync check |
| `split_view2.py` | follow-up on the same clip: lag sweep, joint two-pass solve at the best lag, clean-up, export |
| `clip_analysis.py <run_dir> <label>` | per-part reprojection error and paw swing (tracks vs solve) for a fox concept run |
