# Salvage deckhand animation suite

2026-09-10. Source inspection, a generated run pilot and local repair trials
are complete. A new [authored 0.8-second run](salvage-authored-run.md) is available
with an editable Blender action and revised lower-body rig/mesh. It remains
`needs_review` for tight knee folds and limb strain. Idle/walk suite delivery
and game integration have not started.

## Exact source

`/path/to/home/Documents/ChatGPT/salvage/assets/crew_tripo/crew_pear.glb`

SHA256: `f6bb0c87c0f77bbc0391853d8aa962fcfbc1ffb7c647563a00244ef3725d7dc6`.

This is the moustached pear worker in orange overalls and a teal cap. Salvage
also contains faceted and rounded crew variants; this source is the repaired
Tripo character selected by `--crew-style=tripo`, not the project's faceted
default. It has one mesh, 9,862 triangles, 45 bones, and one animation named
`Animation`. Four bones retain the earlier forearm/hand repairs. The older
Animagic `pear` character has only 41 bones and is not this source.

The current Godot adapter builds a static idle from standing bind legs and the
walk's cleared upper body. Movement samples the same walk at different speeds;
there is no separate running clip. The adapter adds working/contact poses after
locomotion. Its model height is 1.70 m, walk reference speed is 2 m/s, and the
controller's default movement speed is 4.5 m/s. These are integration settings,
not measurements proving that the existing gait matches those speeds.

## First suite

| Clip | Motion contract | Starting point |
| --- | --- | --- |
| Idle | Planted feet; subtle breathing and relaxed weight shift; periodic motion | Existing planted idle is the baseline |
| Walk | Readable alternating contacts, hands clear of the belly, continuous cycle | Preserve the repaired walk as a control |
| Run | Distinct faster gait with flight phase, stronger arm swing, same silhouette | First new generated-motion pilot |

Use one existing skeleton and skin for all clips. Keep horizontal movement
owned by the Godot controller; retain vertical pelvis motion inside each clip.
Measure each gait's effective travel speed before choosing playback rates.
Align left/right gait phases for walk/run blending. Validate idle→walk,
walk→run, and run→idle as well as isolated loops. Existing contact/work layers
must still resolve the same bones and should be checked after locomotion.

Later, prioritize backward hauling, push/pull, lift/carry, and brace/recovery
from the actual game actions. These are follow-up scope, not clips generated
by this inspection.

## Preparation and baseline evidence

Prepared separately under `runs/salvage-pear/` with `--keep-rig`, facing `-y`
in Blender, and a 100,000-vertex ceiling to prevent decimation. The source copy
is byte-identical; the stripped rig is a Blender re-export and must not be
called byte-identical. Blender's re-export increases split vertex count from
9,703 to 9,706 while retaining 9,862 triangles and all 45 bones.

Local outputs:

- `character.json`: stage manifest and source provenance.
- `rig/rigged.glb`, `rig/rig_data.npz`: prepared rig and solver data.
- `rig/turnaround/`: five textured and five tracking reference views.
- `rig/quality/report.json`, `pose_sheet.png`: executed stress probes.
- `baseline/rig_data.npz`: direct inspection of the original animated GLB.
- `baseline/walk.npz`, `walk_report.json`: samples at frames 0–56, 24 fps.
- `baseline/walk_native.npz`, `walk_native_report.json`: original keyed
  interval, frames 1–57, 24 fps, including both endpoints.

The rig's weights, neutral skinning, hierarchy and surface continuity pass.
Generic stress probes flag both legs: distal edge-strain peaks are about
136% and 116%; full-limb peaks are about 136% and 192%. These are local edge
length changes, not whole-leg stretch percentages.

The existing walk also receives `needs_review` from the generic motion gate.
Its surface continuity and finite motion pass. The report flags deformation,
floor penetration, sole spread, slip and sampled loop acceleration. These
results are diagnostics, not proof that every warning is visible damage.

Two compatibility issues need resolving before batch generation:

1. The rig uses substantial weights on thigh/calf twist branches; the primary
   thigh/calf bones have no direct skin weights. Our combined stress probe uses
   the first three bones in sorted descendant order, which includes a calf
   twist bone rather than the anatomical thigh/calf/foot chain. Review probe
   construction and actual animated twist behavior before interpreting or
   repairing this rig. Do not bypass or silently loosen the gate.
2. Existing slip checks assume a stationary world floor. An in-place gait's
   contacting feet move backward relative to the character by design. Check
   contacts after applying the intended controller trajectory, with the correct
   model scale, before using slip to accept/reject these clips.

The original GLB's keys begin at 1/24 second and end at 57/24 seconds, while
the adapter samples a 56/24-second loop beginning at zero. The native endpoints
are close but not exactly equal. The sampled seam-acceleration check fails in
both inspected intervals; simply shifting timing is not a proven repair.
Normalize delivered clips to time zero, use a half-open playback interval,
and assess position and velocity continuity at the wrap without counting an
extra near-duplicate closure sample as part of the repeated cycle.

## Next bounded experiment

Establish a rig-aware, movement-aware baseline on the saved walk. Then generate
one run reference with both legs visible and recover it onto this retained rig.
Review the actual exported run from front, both sides, and the game camera;
check wrists, belly clearance, boot deformation, contacts and loop continuity.
Use that pilot to validate the reusable path before batching other clips.

No Salvage files were changed during inspection or the run pilot. The suite
remains incomplete and rig qualification remains `needs_review`.

## Executed run pilot

Reproduction entry points:

```sh
.venv/bin/python -m experiments.salvage_run_pilot baseline
.venv/bin/python -m experiments.salvage_run_pilot generate
.venv/bin/python -m experiments.salvage_run_pilot recover
.venv/bin/python -m experiments.review_salvage_run
```

Generation resumes the saved request/result. Recovery uses cached pipeline
stages and only the existing dedicated pod; it stops the pod in `finally`.
The pilot's explicit diagnostic override retains the failed rig qualification
and cannot promote the candidate to approved exports. Production policies
and thresholds were unchanged. This was a diagnostic trial, not batch approval.

The first Omni request returned a confirmed terminal downstream service error.
One identical-prompt retry produced the single saved eight-second reference.
There was no quality-based regeneration, new mesh generation or new rigging.

Tracking used 1,990 initial queries, a stabilized crop, and 842 later-frame
queries, including new far-calf/boot coverage. The color filter rejected 8.0%
of initial visible observations, 6.9% in the cropped pass, and 56.8% in the
later-frame pass. Duplicate filtering dropped another 768 track-frames.
The 300-iteration two-pass skeleton solve used the shared implementation;
stationary-world foot locking was disabled for this in-place diagnostic.

The exported take has 192 frames at 24 fps. Visible-track median reprojection
error was about 2.04 pixels (0.347% of projected character height), comfortably
inside the existing skeletal routing limit. That is a camera-fit score,
not proof of correct 3D motion. Actual exported geometry passes correspondence,
surface continuity and roundtrip checks; maximum roundtrip error is about
0.000072% of mesh diagonal. Original source bytes remain unchanged. Reimported
rest vertices, weights, hierarchy, faces and bone heads match the prepared rig
within 1e-6; rest-axis matrix roundoff reaches about 4e-6, so this is not an
exact byte-preservation claim for the re-export.

**Visual decision: needs revision.** The legs reproduce a recognizable running
motion, but front-view inspection exposes arms held wide near the T-pose instead
of the bent, forward/back arm swing in the source video. The side view hides
this depth/pose error. Both-side and front views were rendered from the actual
GLB, then checked in a decoded eight-time contact sheet. This is not a Godot
integration test or continuous self-intersection certification.

The generic checks also flag boot/leg deformation (peak local edge strain about
140% left and 166% right), penetration (3.63% of diagonal), sole spread, slip,
acceleration and full-take playback. In-place contact metrics still require
controller-space interpretation; the visual arm problem is independent of that
calibration. Switching to the explicit thigh/calf/foot diagnostic probes reduced
baseline stress peaks substantially but did not eliminate deformation failures.

The closest candidate cycle spans recovered frame indices 116–144 (28 playback
frames, about 1.167 seconds). It matches inferred foot phase and passes the
foot-position and foot-velocity tolerances, but its pose gap is 0.308% against
the unchanged 0.25% limit. No loop was forced or labeled accepted. The original
saved walk, evaluated as 56 playback frames without its near-duplicate endpoint,
passes the existing seam step/acceleration thresholds; merely including the
closure sample as another playback frame had created a false seam failure.

Local evidence root: `experiments/out/salvage_run_pilot/`.

- `reference.mp4`, `request*.json`, `video_failure.json`, `retry.json`: one
  successful source clip and both request outcomes.
- `baseline.json`, `anatomical_probes.json`, `query_coverage.json`: local baseline
  and rig/visibility diagnostics.
- `result.json`, `raw_quality/report.json`, `rig_preservation.json`: actual
  skeletal export, measurements and preservation inspection.
- `loop_selection.json`: rejected cycle and explicit tolerances.
- `review/comparison.mp4`, `review/contact_sheet.png`: source beside the actual
  textured GLB from source, opposite and front views.
- `pod_final.json`: dedicated pod `9863e71m70hkst` verified `EXITED`; recovery
  occupied about 509 seconds including startup, tracking, local fit and export.

The saved video/tracks have now been reused for a constrained arm trial; see
[the arm-refit findings](salvage-arm-refit.md). The retained candidate brings
the arms into a bent running posture while preserving the torso and legs,
but sacrifices visible-arm tracking accuracy and exposes elbow skin stretching.
The subsequent [balance trial](salvage-balance-refit.md) also reduces the
persistent sideways body lean by jointly correcting pelvis, torso and legs.
The subsequent [run repair pass](salvage-run-repairs.md) changes the skin weights,
solves moving-belt foot contact and delivers a 1.1667-second periodic run. The
loop and floor checks now pass, but localized strain/sole-spread and dense
acceleration failures keep it `needs_review`. Validate this repaired skin on
other clips before using it for the full suite.
The far arm has no trusted observations: its motion is inferred from pose and
gait priors. A plausible pose or low single-view tracking score alone must not
green-light the animation suite.
