# Turning hop: shape projection before decoder anchor reuse

**Result: rejected. Earlier projection does not meaningfully improve on posthoc repair.**

One bounded decoder-only experiment on the existing beagle turning hop. Reuse
the exact 31 saved motion latents and native opening mesh. The baseline and prior
posthoc shape repair remain immutable. No source generation, Stage I inference,
new SkinTokens, original-mesh transfer or rig fitting belongs to this trial.

## Intervention and controls

First replay the upstream stride 8 decoder and require exact output hash parity.
Then apply the unchanged four-hop local/global shape solver (data weight 0.03,
20 iterations) after each decoder window and before MeshBank stores its outputs.
Use the clean opening as the permanent rest reference. Keep upstream first-write
ownership and window schedule 0–15, 8–23, 15–30. This is CPU projection within the
GPU inference workflow; it does not modify learned decoder weights or diffusion.

Guard the actual selected anchor before every new window. In each fixed opening
surface patch, reject if more than 5% of edges exceed 2x or fall below 0.5x their
opening length, or more than 1% of triangles fall below 0.1x their opening area.
Also reject an anchor whose projection's whole-mesh p95 edit exceeds 0.1 opening
body height. These are experimental propagation bounds, not trained anatomical
criteria or final acceptance. Save raw and projected windows even when rejected;
never substitute a frozen pose to make a blocked sequence appear complete.

Local controls accept the unchanged and rigidly transformed actual dog, reject
uniform 4x stretching, and reject nonfinite geometry. Preserve the earlier solver's
rigid/bent-tube controls and known clean-input bias. After retrieval, validate the
actual anchor used against previously retained projected vertices, first-write
assembly, original frame 0, faces, frozen inputs and unchanged latent hashes.

Before the candidate run, raw baseline anchors 0, 8 and 15 all pass this coarse gate.
Frame 16 fails local collapse checks; frame 17 fails extensive stretch/collapse
checks. Thus visibly damaged anchor reuse is not established as the first cause.
Save window predictions to distinguish new damage inside a window from propagation.

## Review and scope

Compare source / raw / posthoc / decoder-boundary projection at every native pose
from both sides and a quarter view. Report motion changes and local geometry
separately. A gate pass or lower strain cannot approve the wrong body pose.
The 20-iteration soft prior is not a hard distortion bound, collision constraint,
source-image fit or guarantee of convergence. This experiment tests intervention
timing and feedback, not all possible constrained reconstruction methods.

Artifacts: experiments/out/dog_turn_hop_constrained/. The complete 31-frame result was retrieved and hash-verified; the GPU is stopped.
No shared defaults are promoted.

## Infrastructure interruptions and recovery

Attempt 1 reproduced the baseline exactly and completed projection of window 0.
The monitor then failed to parse the detailed status record and stopped the GPU.
This was initially attributed to a concurrent rewrite; inspection subsequently
identified the job service's 20KB exec-output limit. The status record exceeded
that limit. Atomic writes protect against partial reads, but do not solve output
truncation. The monitors now request compact status fields and retrieve full
records through file download. The actual atomic writer also passed 500 concurrent
updates with no partial reads.

A read-only reconciliation after restart confirmed that temporary outputs were
lost. One retry used persistent storage and unchanged algorithm settings. It
stopped during replay after filling the persistent quota; failure/status writes
were empty and the exited process was still marked running. The job-service log
showed that a quota error closing a log can prevent its completion status update.
The local service implementation now publishes the real exit status even if log
closure fails; all four agent tests pass. This service fix was not deployed to
the already-running pod.

The partial retry was archived and hash-verified locally before freeing only this
experiment's remote files. Its first two raw windows reproduce baseline frames
0–23 exactly. A continuation reused them, decoded the remaining baseline window,
and reused the identical baseline first window as the candidate's first raw
window. Later candidate windows were decoded from projected anchors. No video,
Stage I prediction, model weights or constraint parameters changed. The compact
monitor attached to that same continuation without restarting computation.

Retain attempt1/, quota-interruption/, quota-partial.tar.gz, reconciliation,
recovery and job receipts. Account for both pod sessions and all worker launches;
the continuation's runtime alone is not the complete cost of this experiment.

## Result

The full baseline replay matches the original vertex/face file hashes exactly.
Frozen motion latents and input artifacts remain unchanged. The actual anchors at
frames 8 and 15 exactly match their earlier retained projected meshes; their
projection p95 edits are 2.36% and 2.64% of opening body height. All anchor guards
pass. First-write window assembly matches the candidate output exactly. Frames
0–15 match the earlier posthoc repair within 4.45e-8 body heights per coordinate.

Both later windows nevertheless produce raw geometric failures starting at frame
16, even with corrected anchors. Projecting them delays some gate failures but
leaves the body visibly twisted and the legs crossed. All 31 poses were inspected
from three views beside source/raw/posthoc counterparts. No original mesh transfer
or rig fit was attempted.

| Final-frame measure | Raw | Posthoc repair | Decoder-boundary projection |
| --- | ---: | ---: | ---: |
| Edges stretched beyond 2x |19.56% |3.30% |3.43% |
| Edge-length ratio p95 |6.01 |1.74 |1.77 |
| Triangles below 0.1x opening area |2.77% |0.151% |0.171% |

Across the sequence, candidate versus posthoc vertex displacement p95 is 1.30%
of opening body height; the maximum is 11.19%. The small overall change does not
restore the action. The ending tail still fails the local stretch guard.

45 of 45 window projections reached the fixed iteration budget without
convergence. This is a failed bounded soft-projection experiment, not proof that
all constrained reconstruction is impossible.

The useful conclusion is narrow: moving this same shape repair earlier does not
solve the failure. Cleaner anchors still yield bad subsequent predictions. The
relative contributions of latent motion and displacement decoding remain unknown.
Do not promote another stiffness/overlap sweep or fit the target rig to this
rejected surface. A future diagnosis should inspect the predicted per-frame 3D
shapes before temporal vertex deformation to separate bad shape prediction from
bad correspondence; that is proposed, not run here.

Follow-up: the [independent latent-shape diagnosis](dog-turn-hop-latent-shapes.md)
has now run on the same frozen latents. It avoids the late ribbon deformation,
but reveals broken jump limbs even without temporal tracking. This does not
change the rejection of the projection experiment documented here.

All three MP4s decode completely; each video and GIF has 31 native frames at 6 fps.
Repetition is for inspection, not a qualified animation loop. The 35 remote
manifest files were retrieved and verified before shutdown. Runtime/cost includes
the interruptions described above; the final candidate itself took 328.7 seconds.
The final continuation loaded for 262.1 seconds and took 601.9 seconds overall,
excluding earlier attempts, retrieval and service recovery. Four local agent
tests pass after the log-quota completion-status fix.
