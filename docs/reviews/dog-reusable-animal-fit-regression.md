# Reusable animal fit on the saved dog trot

2026-09-22. This is a **development regression**, not held-out animal or motion
evidence. The saved dog ActionMesh trot, original-mesh dense transfer, and
unchanged 31-bone SkinTokens rig were already used to develop this route. The
new reusable `animagic.animal_skin_fit` module ran once with a dog profile and
without a code edit, GPU call, weight repair, contact correction, or overwrite
of the earlier dog fit. Inputs and results are hash-bound in
`experiments/out/dog_actionmesh/generic-skin-fit-regression/metrics.json`.
The surface, paw-center and stride comparison below is recomputed by
[the read-only audit script](../../experiments/audit_dog_reusable_fit.py) and saved
as [diagnostics.json](../../experiments/out/dog_actionmesh/generic-skin-fit-regression/diagnostics.json).
It verifies that the two evaluated fits use exactly the same dense target and
refuses to overwrite a different existing diagnostic. Reproduce it with
`.venv/bin/python experiments/audit_dog_reusable_fit.py`.

The profile is `profiles/animal_skin_fit/dog_actionmesh_trot.json`. Its exact
bone-name angle limits follow the saved skeleton's spine/head/leg/tail chains
and leave room for the previous dog's observed joint ranges. The 3,000-sample,
220-iteration budget, seed, and angle regularizer follow the older fit; the new
module uses bounded angles and a different vertex sample, so this is a
compatibility check rather than an isolated solver ablation. The profile was
declared before this run and was not retuned afterward.

| Check | Reusable fit | Earlier saved fit |
| --- | ---: | ---: |
| Original-to-rig rest maximum | 1.91e-7 units | <1e-5 gate |
| Coincident source seam trajectory gap | 0 across 3,840 pairs | Not reported |
| Opening target maximum | 1.91e-7 units | <1e-5 gate |
| Surface p95 after frame zero | **3.40%** of height | **3.30%** of height |
| Surface RMS after frame zero | 1.66% of height | 1.60% of height |
| Front-left paw-center p95 | 2.95% of height | 3.21% of height |
| Front-right paw-center p95 | 2.96% of height | 2.73% of height |

All 31 frames at 8 fps were fitted. The reusable fit had 23,558 rig vertices,
3,000 fitting samples and 20,558 spatially unsampled vertices. Its whole-clip
surface p95 is 3.35% of height; unsampled-vertex p95 is 3.36%. The opening
evaluates within 8.28e-8 units of the rig rest pose. All four paw-center p95
values and fore/aft range ratios satisfy the older dog protocol's numeric paw
and stride gates, but the **3% whole-surface gate still fails**. These numbers
compare to the same inferred dense clip, not independent 3D motion truth;
better paw-center scores do not establish that paw shape or support improved.

The fit itself took 2.14 seconds locally, about 4.28 seconds including process
startup and saving, with no new GPU work. The first attempted shell wrapper
stopped immediately because macOS lacks `timeout`; a Python 300-second subprocess
limit then ran the single fit successfully. The diagnostic outputs contain
`motion.npz`, `evaluated.npz`, and `metrics.json` only. No new GLB, Blender/Godot
parity, visual paw review, ground/contact qualification, loop, or user acceptance
is claimed. Keep the original dog output selected until those checks pass for a
specific candidate.
