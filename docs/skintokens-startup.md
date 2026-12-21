# SkinTokens GPU startup

Update: the [armature export repair](skintokens-export-repair.md) now passes native
and retained-mesh load/export/reload on the saved character. The repaired fast
service is enabled for this project; shared defaults remain opt-in. The failed
attempts below remain historical evidence. No new model prediction was needed.

The first measured improvement is to defer the model import in the Blender
service. A stopped-pod trial reached Blender readiness in **201.31 seconds**;
pod resume through agent readiness took **37.84 seconds**. Total benchmark wall
time, including upload, polling, evidence download and pod stop, was 247.59 seconds.
It ran no checkpoint load, inference, or animation generation. The pod was stopped
afterward (`EXITED`).

Filesystem cache state was not controlled. A subsequent stopped-pod I/O check
reached service readiness in 27.17 seconds with the same adapter, illustrating
substantial cache/host variability. Treat 201.31 seconds as one observed startup,
not a guaranteed latency or an isolated causal estimate of the import change.

The preceding conditioned job took 1,139.87 seconds overall, with Blender
readiness observed around 12–14 minutes. Its original log did not isolate all
phase durations. The new number is a service-startup measurement, not a claim
that the complete 19-minute prediction/export job now takes four minutes. This
is one stopped-pod observation, not a controlled cold-filesystem A/B benchmark;
storage cache and host variability are not isolated.

## What changed

Upstream `bpy_server.py` imports `src.server.spec`, which imports `TokenRig` at
module scope. This brings in the model stack before the file service can even
answer `/ping`. Blender's file loading/export operations do not call `get_model`.

`animagic/remote/skintokens_bpy_start.py` loads a guarded in-memory adapter of
`spec.py`. It moves `TokenRig`'s import into `get_model` and postpones its return
annotation. TensorPacket keeps its original module identity; torch serialization
and the actual model factory remain available. The upstream checkout, venv,
checkpoint, generation code and inputs are not edited. The source adapter accepts
only the inspected `spec.py` SHA256
`eebfd997efa912c07e2658e023614ad7e5f767a6efe9f72c06679dabe5203955`
from upstream commit `273b691d35989d71cd17ff2895fdc735097b92d1`.
An unknown source version fails before launching inference.

The launcher runs under system Python, launches only one Blender service under a
file lock, reuses an already-ready service, records readiness time and import
timings, and terminates its own child on startup failure/timeout. Reusing an
existing service is explicitly labeled as unverified mode, so it cannot be counted
as a fresh optimized startup. It never stops another job's existing service.

The backend exposes the guarded path through
`ANIMAGIC_RUNPOD_LAZY_BPY_START=true`. It remains **opt-in** across deployments and
is now enabled in this project's local settings. The subsequent parser adapter
fixes actual armature-object references and clears weights over the actual mesh
vertex count. Native and retained-mesh export/reload now pass; see the repair
report for the parser's additional source hash guard and numeric evidence.
A complete conditioned inference job has not been repeated with this adapter.
The existing conditioned prediction is reused locally without regeneration.
Per-rig startup receipts and job logs are retained when a later stage fails.

File upload handling also changed: both small uploads and multipart chunks now
retry transient HTTP/connection failures up to three attempts with identical
bytes and destination paths. This addresses an observed proxy 404 immediately
after successful agent health. The retry does not apply to GPU job submissions.

## Measured remaining cost

The live log reports `model_imported: false` and `transformers_imported: false`.
Significant cumulative import times were torch 118.86 seconds, trimesh 44.39
seconds, and the outer bpy import 20.99 seconds. These cumulative values include
dependencies and must not be summed indiscriminately. There is still substantial
startup cost in libraries loaded from the persistent `/workspace` environment.
The earlier sampled process was frequently waiting for filesystem responses;
network-volume metadata/import latency remains a hypothesis, not a measured
disk-throughput attribution.

The object/data-name lookup repair and saved asset load/export/reload smoke are
now complete. A further startup experiment could compare a pinned
runtime image containing Python packages against this persistent-venv baseline.
Keep model weights and run artifacts persistent; distinguish one-time
image preparation from every-boot time. Only then consider a resident inference
worker that loads a checkpoint once for an authorized batch. Stop the GPU after
the batch rather than paying for an indefinitely warm pod. No runtime image,
warm model worker or new serialization protocol was built in this change.

## Evidence and reproduction

The first resume request failed with RunPod's generic `Failed to resume pod`
message; no cause was established. The second bounded request succeeded. The
successful startup-only job was `af56a3cb81ff` on pod `9863e71m70hkst` (A100 80GB).
Evidence is in `experiments/out/skintokens_startup_lazy/`: `attempt.json`,
`service.json`, `job.json` and `imports.log`. The executed startup script SHA256
is recorded in the attempt receipt.

Three I/O smoke attempts are preserved separately:

- `skintokens_startup_smoke`: proxy 404 during source upload, before a service job.
- `skintokens_startup_smoke_retry`: source load succeeded (23 joints, 9,862
  triangles), but the harness sent the full asset directly in its export HTTP
  body rather than using upstream's payload-file pointer. The export transport
  failed; that first harness did not preserve stderr, so its exact HTTP error is
  unknown. The next version records stdout, stderr and return code.
- `skintokens_startup_smoke_rpc`: the client now uses upstream's payload-file
  protocol. Source load and serialization succeed; export returns the same
  upstream armature-name exception as before. Service startup was 52.19 seconds.
  `attempt.json`, `export_transport.json`, the serialized response and the server
  log preserve the failure. The pod is stopped after every attempt. There were
  zero model predictions across all these operational tests.

The smoke runner is `experiments/smoke_skintokens_startup.py`; it requires
`--upstream PATH` pointing to the inspected upstream source for trusted local
Asset deserialization. Its native-export checks intentionally do not certify
texture retention, transfer, skin deformation or full inference. A failure is
retained, not converted to a passing result by clearing armature metadata.

```sh
.venv/bin/python -m experiments.benchmark_skintokens_startup
```

The runner requires the existing stopped pod, performs one attempt, retrieves
logs and always requests pod stop. It refuses to silently rerun an attempt with
an existing receipt. It does not create another pod or install environments.

Local tests cover guarded source rejection, lazy model-factory behavior,
serialization class identity, ready-service reuse, early failure, actual child
termination on timeout and backend log retention after later-stage failure.
Tests also verify identical-byte upload retries and no replay of failed job
submissions. That checkpoint passed 165 tests. The subsequent repair passes 169
tests plus four real Blender fixtures; its successful export is a new hash-bound
artifact, not a relabeling of the failures above. End-to-end inference latency
remains unmeasured.
