# Dog turning hop: a clean jump constraint inside ActionMesh

Status: rejected; execution and artifact checks passed. No export or workflow-default promotion. Prior rejected hop
results remain rejected. SkinTokens remains the required final delivery rig.

## Hypothesis and scope

The direct single-image reconstruction of source frame17 is much cleaner than
its temporal StageI reconstruction. Test whether supplying that pose as an
additional known latent improves the **unsupplied neighboring frames** and
tracking. Improvement at supplied frame17 alone is not evidence of recovery.

This is novel-motion video reconstruction on the same beagle turning hop:
31frames at6fps from the frozen AI video. No new video, Stage0 generation,
rigging, skin optimization or manual paw repair. Actual results here are
diagnostic meshes; eventual delivery remains a SkinTokens skeleton and skin.

## Coordinate and conversion preflight

The direct pose has an independent scale/orientation prior. A single deterministic
trimmed similarity fit to the saved stride8 StageI shape estimates scale0.81217,
rotation15.47degrees and translation[-0.04963,-0.06933,0.00434]. This fits an
imperfect prediction, not ground truth. Preserve both the original direct pose
and the aligned pose. There is no proof of shared identity, hidden anatomy,
camera calibration or world heading.

Encode32768 surface samples with native-coordinate xyz and face normals into
2048latent tokens. The upstream FPS import is disabled; this experiment supplies
deterministic CPU greedy FPS on the upstream-equivalent8192-point random subset.
Use pretrained VAE weights, float16 and posterior mean. Record that sampling
implementation change; do not describe the encoder path as unmodified.

Before motion generation, decode the encoded pose with the unchanged spatial
decoder. Frozen gates relative to opening mesh height: bidirectional sampled
surface p95<=2.5%, p99<=5%, each populated fixed spatial octant p95<=4%, and
largest connected component>=99.5%of surface area. These are conversion checks,
not anatomical truth or a substitute for visual review. Stop before StageI if
any gate fails. No threshold or seed sweep.

## Conditional motion trial

If conversion passes, preserve saved frames0–15. Replay baseline window8–23,
seed45; require agreement within1e-5. Then condition candidate window8–23 on
frames8–15 plus clean17, followed by window15–30, seed46. Known latent values
must stay fixed; save them in sorted timestep order. The original image context
must match exactly.

Read out independent candidate shapes16–30. StageII uses only the original
opening mesh topology, stride8; **do not insert independently reconstructed
frame17 as a mesh anchor**. Replay the frozen baseline StageII within1e-5 before
interpreting its candidate. One GPU session,2100second worker cap.

## Review and provenance

Output: `experiments/out/dog_turn_hop_pose_anchor/`. Protocol freezes inputs,
source code hashes, controls and gates before inference. Alignment is an inferred
prior. Camera views and mesh presentation match the frozen baseline; all
triangles are retained. Quantitative geometry stays in code; no TypeSafe service
call is needed for these checks.

Review local paws, body shape, source action and temporal changes separately.
If motion runs, inspect every native pose under both sides and a quarter view,
especially unsupplied16/18/19 and the held ending. Strain improvements cannot
waive missing action or damaged anatomy. Contacts, skeletal transfer, engine
roundtrip, rendered engine playback and held-out generalization remain unchecked.

Conversion preflight passed: bidirectional surface p95=2.160% of opening
height, p99=2.627%, worst populated octant p95=2.653%; one connected surface.
Agent inspection of both side cameras and the quarter camera finds the jump
body/limb shape retained with rounded detail. This does not establish source
pose truth or hidden paw correctness. All pretrained weights loaded without
missing/mismatched keys.

The completed results and hash-bound agent review are recorded below. User
acceptance is unknown; authorizing the test is not acceptance of its output.


## Operational interruption (preserved)

Attempt1 finished the mesh conversion, unchanged StageI replay and both
candidate windows, then stopped at a byte-hash check before candidate serialization.
The saved opening latent is float16; the remaining motion latents are float32.
Stacking preserves every value but promotes the opening tensor to float32, so
its raw-byte hash differs. The baseline replay had **zero numerical error**,
although its byte/dtype `exact` field was false.

Preserved `dog_turn_hop_pose_anchor_attempt1/` contains the original worker,
protocol, traceback, run record, recovered archive and stopped-GPU receipt.
One technical retry reuses its encoded pose, conversion report and zero-error
baseline control. The corrected worker checks unchanged values then restores
all sixteen frozen items verbatim, and saves each generated window before later
checks. Seeds, conditions, alignment, models and quality gates are unchanged.
This is an execution recovery, not another parameter trial. Both GPU sessions
and all calls will be counted in the final report.


## Completed result — rejected

The unchanged StageI replay has zero numerical error; the baseline StageII
replay has exactly equal vertices and faces. The image context matches exactly,
all first sixteen latent values/dtypes are preserved, and the first sixteen
tracked poses are unchanged. The supplied frame17 spatial extraction matches
the earlier conversion result exactly. These controls passed; the candidate's
animation quality did not.

| Measure | Frozen overlap baseline | Extra clean pose |
| --- | ---: | ---: |
| Mean edges longer than twice rest, unsupplied changed frames | 11.41% | 14.56% |
| Mean triangles below one tenth rest area, same frames | 1.09% | 2.29% |
| Worst p95 absolute log edge strain, same frames | 1.6608 | 1.7010 |
| Takeoff frame16 edges longer than twice rest | 1.63% | 9.56% |
| Takeoff frame16 largest connected surface area | 98.78% | 91.89% |
| Landing frame18 largest connected surface area | 97.97% | 92.80% |
| Compression frame19 largest connected surface area | 98.32% | 88.38% |
| Final frame30 edges longer than twice rest | 13.60% | 16.00% |
| Held-ending mean per-step p95 vertex movement / opening height | 7.71% | 5.59% |

Unsupplied changed frames are16 and18–30. Frame17 is deliberately excluded from
that group because we supplied its clean geometry. Ending movement covers six
transitions24→25 through29→30 at6fps; it includes body, tail and deformation,
not root-aligned foot jitter or physical velocity. Lower movement cannot waive
broken shape. Some late independent poses look more recognizable, but their
surfaces remain rough and fragmented.

Codex agent inspected the conversion under three cameras, every changed pose
16–30 in ordered source/baseline/candidate sheets for both independent and tracked
meshes under opposing side and quarter views, plus unchanged tracked0–15 in the
quarter view. The unchanged first16 geometry/cameras also retain the prior
hash-bound baseline review. Additional full-size inspection covered frame18
independent and tracked surfaces and the packaged comparison layout. This is
ordered native-pose inspection, not a claim of real-time engine playback.

The supplied independent jump stays coherent. Unsupplied takeoff gets markedly
fragmented; landing and compression remain anatomically poor. Tracked frame16
already tears into sheets, and broad stretched sheets/ribbons persist through
landing and the end. The clean supplied frame itself also has a damaged tracked
surface. No part filtering, smoothing or downstream rig repair was applied.

Six source/baseline/candidate MP4s and GIFs show both representations from three
fixed cameras, at native6fps without interpolation. All six MP4s fully decoded.
No frame was clipped. Representation remains **unrigged diagnostic mesh motion**;
there is no new SkinTokens fit, skin, game export or engine validation. No user
acceptance is attributed.

## Interpretation and next hypothesis

Observed: a clean independent pose can survive geometric alignment and VAE
conversion, but this hard known-frame insertion worsens neighboring predictions
and does not repair temporal mesh tracking. Passing a static conversion check
is insufficient evidence of compatibility with the motion model.

Not established: whether the dominant mismatch is independent shape identity,
latent statistics/token organization, inferred alignment, the novel conditioning
mask, or the model's response to this rapid turn. This test changes a specific
constraint bundle and does not isolate those mechanisms. It does not prove
that extra pose information is inherently unusable.

A bounded follow-up could fit the **existing temporal latent** toward the clean
surface while retaining its motion prior, then repeat the unchanged neighbor
and tracking checks. That would test softer geometric guidance rather than
promote this rejected hard constraint. It has not been run. SkinTokens remains
the required final rig; no further rig fitting is justified by this result.

## Execution and reproducibility

- Attempt1:540.41 seconds GPU session, one mesh encoder call, one baseline and
  two candidate StageI windows; stopped at the documented storage-type guard.
- Corrected retry:752.74 seconds GPU session, reused encoded pose/control,
  two candidate StageI windows, fifteen spatial shape extractions and two
  StageII decodes. Worker time682.54 seconds, including288.58 seconds imports.
- Total:two GPU sessions (about21.6 minutes), one encoder call, five StageI
  window calls including repetition, two StageII decodes. Both sessions ended with the pod stopped.
  No Stage0 generation, new AI video, TypeSafe API call or SkinTokens call.
- Validated16 frozen source artifacts,46 input files and35 retrieved manifest
  artifacts. First16 independent readouts are reused only after exact latent
  value/dtype checks. `validation.json` records integrity, not motion acceptance.
- `visual-review.json` binds the agent's observations to reviewed image hashes;
  `workflow-review.json` seals artifacts and implementation hashes. Final status
  is rejected; export=false and default_promotion=false.

Reproduction scripts: `prepare_turn_hop_pose_anchor.py`,
`run_turn_hop_pose_anchor_gpu.py`, `dispatch_turn_hop_pose_anchor.py`,
`measure_turn_hop_pose_anchor.py`, `render_turn_hop_pose_anchor.py`,
`package_turn_hop_pose_anchor.py`, `validate_turn_hop_pose_anchor.py` and
`finalize_turn_hop_pose_anchor.py`. The preserved first-attempt worker records
exactly what ran before the correction. `prepare_turn_hop_pose_anchor_retry.py`
records the technical recovery without overwriting that evidence.
