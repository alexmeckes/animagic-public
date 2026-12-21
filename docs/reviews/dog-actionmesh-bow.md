# Fresh dog play-bow test with prospective retrieval

2026-09-16. User requested a new animation after the TypeSafe retrieval benchmark.
Keep the current beagle, original geometry/materials and trot-corrected 31-bone
SkinTokens binding. The new action is one play bow then return to standing.
This is video reconstruction, not an authored action. No new rig generation or
jump-specific skin patches are adopted.

Before generation, `typesafe-before-generation.json` under
`experiments/out/dog_actionmesh_bow/` freezes the actual planning query, corpus
hash, lexical rankings, raw TypeSafe request/response and selected source.
TypeSafe selected `dog-bounded-paw-repair.md` with returned confidence .99.
That record motivates retaining separate paw-core and wrist-transition strain
checks. The query explicitly described prior wrist pinching; this is a relevant
memory retrieval, not an independent diagnosis or proof of saved work.

## Source gate

The first five-second Kling source has a recognizable bow and complete return,
but eleven sampled frames show the hind paws rising during the bow instead of
remaining supported. It is rejected before ActionMesh inference. Preserve its
video, request ID, source-overview and source-review. No GPU ran on that clip.
The initially attempted local mask stage also exposed a missing library in the
main Python environment; the existing cached MoCapAnything runtime contains the
masking dependencies and is used for the revised source instead.

One changed-hypothesis source revision is in
`experiments/out/dog_actionmesh_bow_ground/`: render the original dog over a visible
matte floor/contact shadows, slightly elevate the fixed view, reduce bow depth
and explicitly keep the hind feet in place. It is a second video with different
conditioning, not a rerun of unchanged input. Review before deciding GPU admission.
No further source sweep is planned in this bounded experiment.

## Intended comparison and limits

Reuse the prior 31-frame ActionMesh, dense patch/edge transfer and 220-iteration
skeletal fit settings, with new first-pose anatomical registration. Inspect raw
motion before original-mesh fitting. Evaluate new pose fidelity, paw centers,
orientations, distal shape and wrist transitions separately. Prior trot endorsement
does not qualify this binding for every pose. New source phases are reviewed;
old jump flight/contact labels must not be reused.

The GPU wrapper checks writable container storage, saves only deformation arrays
and retrieves them before stopping. The previous duplicate-output volume-quota
failure motivates this change. No model settings change, no blind inference retry.
Executed adapted stage sources and their hashes are retained per case; original
experiments are untouched. Dense and rig exports, when reached, remain diagnostic
until reviewed. Native serialization parity is separate from engine/contact quality.

Revised source passed a diagnostic review: all 31 masked inputs and eleven RGB
support samples were inspected. Hind support now reads consistently; the complete
bow/return and final hold remain visible. The source is deeper than the shallow
prompt and returns quickly over roughly half a second. These limitations remain;
source quality is not physical contact truth. The completed results are below.

Runtime attempt 1 failed in model construction before inference with persistent
volume quota exhaustion, despite ample temporary disk space. The agent still reported
the job running after the worker wrote a failure record, while its log remained
empty. The exact cause of that stale status was not isolated. Preserve `failed-runtime-01/` and `failed-load-record.json`.
Only duplicate uploaded archives whose SHA256 matched saved local copies were
removed (48,344,154 bytes); original experiment outputs and weights remain. The
pod was stopped. A single infrastructure retry uses unchanged source/model
settings, tests actual 16MiB writes on both filesystems, and reads the worker's
record directly. This is not an inference quality rerun.

## Completed result

One successful ActionMesh inference (seed44, 31 poses at6fps) produced a coherent
bow/return. The runtime retry loaded models in138.6seconds and inferred/saved in
260.8seconds; total GPU session including startup/imports/retrieval was567.3seconds.
Both sessions have stopped-pod receipts. No new SkinTokens prediction or binding
edit occurred. The first runtime failure happened before inference.

The bounding-box affine initialization of34 inherited original-anatomy anchors
was reviewed in four calibrated source views and retained without manual movement.
It is approximate surface registration, not recovered joint truth. All31 raw,
dense and skeletal native frames were inspected from both sides. Original texture
pixels and the trot-corrected rig are exact. Raw mouth/ear shape and narrowing
front feet remain upstream limitations. The source-facing and opposite views
show a recognizable bow and return on the original character, with curved
forelegs/wrists and residual paw orientation/placement error.

| Measurement | Result | Interpretation |
| --- | ---: | --- |
| Dense edge-strain reduction |39.2%| Passes inherited30% transfer control |
| Skeletal whole-surface p95 error / height |4.20%| Fails3% fidelity gate |
| Front paw center p95 / height |3.53% /3.80%| Both fail3% gate |
| Front paw fore/aft range retained |83.8% /81.7%| Fails inherited85–115% diagnostic |
| Rig wrist-transition p95 log-strain |.240 /.188| Kept separate from paw core |
| Dense wrist-transition p95 log-strain |.324 /.348| Target is itself deformed |
| Rig paw pitch at2.5s |21.9° /30.9°| Dense patches18.3° /19.8°; not video joint truth |
| Actual GLB native reimport maximum error |3.33e-6units| Passes1e-4 serialization gate |

The range measure is inherited from walking and is not a meaningful stand-alone
acceptance contract for planted hind paws; the right hind small-motion range ratio
is157%. Do not use that ratio alone to reject an otherwise good bow. Independent
surface and front-paw fidelity failures remain regardless. No thresholds changed.
At the ending, skeletal first-to-last surface p95 displacement is4.43%H and final
second motion range p95 is2.27%H. This is a one-shot, not a qualified seamless loop.

The packaged MP4 shows source / dense original surface / actual exported skeletal
GLB in columns and two model views in rows. The same single source is repeated.
All121 skeletal24fps samples are finite, and the31 native keys pass parity.
The video fully decodes. Full-size packaged frames60/96 were reviewed in addition
to native sequence sheets; no independent continuous real-time or engine review
is claimed. Final status: **diagnostic action reproduced; quality gates failed**.
No user acceptance inferred and no defaults promoted.

## Prospective TypeSafe result

After raw recovery, before joint fitting, the second saved query described the
actual thinning feet and torso distortion. TypeSafe retrieved
`dog-jump-front-paw-diagnosis.md` (confidence.63), reinforcing that an imperfect
recovered target must not be treated as true anatomy or fixed by skin alone.
It selected a relevant precedent before the new rig-fit result existed.

At planning, BM25 selected the unrelated-influence report while TypeSafe and
TF-IDF selected the wrist-transition report. After recovery, all three selected
the upstream-paw report. **There is no demonstrated improvement over TF-IDF on
this live case.** Retrieval was advisory; Codex visually rejected the first
source and selected the floor/prompt revision. TypeSafe did not see video, fix
geometry or independently discover the defects; it consumed the agent's written
observations. No savings or acceptance claim follows from two queries.

## Saved delivery

Main case: `experiments/out/dog_actionmesh_bow_ground/`.

- `comparison.gif` and `comparison.mp4`: three-stage, two-view comparison.
- `skeletal/fit/dog-skintokens-bow_ground.glb` and `.blend`: original31-bone rig.
- `dense/dog-dense-transfer.glb`: original surface with morph animation, not a rig.
- `workflow-review.json`: artifact hashes, numeric failures, review limits, stop receipt.
- `typesafe-after-recovery.json`: prospective query and raw response; first query is
  retained with the rejected source in `dog_actionmesh_bow/`.
- `failed-runtime-01/`, `storage-recovery.json`: preserved infrastructure failure.

Next evidence should address the upstream paw/foreleg deformation and distinguish
its transfer from fitting-induced orientation error. Keep this raw/dense/rig set
as the frozen comparison; do not repeat the rejected weight-stiffening repair or
claim that more target weight would make the imperfect recovered target correct.
