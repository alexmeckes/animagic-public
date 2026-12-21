# RunPod portable cache recovery

Started 2026-09-22 to unblock the saved boar walk. This is infrastructure work;
it does not count as a SkinTokens prediction or ActionMesh recovery.

## Cause and recovery

The old A100 pod (`9863e71m70hkst`, US-MO-1) retained its workspace but its host
had no free GPU. Restarting the same pod could not move that disk to another
machine. The console's automatic migration also reported no available instance.
The console's **Start Pod using CPUs** option recovered access to the files.

A replacement A100 pod (`wut8lio0eue2y7`) was created in CA-MTL-3 using the same
image, `runpod/pytorch:1.1.0-cu1281-torch280-ubuntu2404`. Its `/workspace` is the
new 200GB standard network volume `jp23hhjhz4` (`animagic-cache`). REST metadata
verifies the attachment; the installed Python SDK omits `networkVolumeId`.

The original workspace contains about 155GB of allocated files. Direct rsync
copies preserve environments, weights, source checkouts and saved experiments.
Independent top-level directories copy in four batches concurrently. Agent
code/logs and ephemeral job records are excluded so the replacement keeps its
own running agent and credentials. No source files are deleted. Both images have
matching installed system-package inventories and Python 3.11/3.12 versions.

All ten copied top-level trees passed an independent content-and-symlink
checksum comparison. The ephemeral migration SSH key was removed. The old CPU
recovery pod is stopped and retained as a recovery copy. The replacement and
network volume are adopted in local configuration; restart validation is recorded
in the migration receipts. The replacement resumed to a healthy A100 agent in
28.7 seconds; all 43 saved ActionMesh files and the SkinTokens rig still matched
their hashes. Both task-owned pods were then confirmed `EXITED`. Storage charges
continue for the portable volume and retained original disk.
Private state backups and job receipts live under the ignored
`experiments/out/runpod_migration_20260922/`; do not commit credentials.

## Launcher behavior

- `ANIMAGIC_RUNPOD_NETWORK_VOLUME_ID` binds the intended portable workspace.
- `ANIMAGIC_RUNPOD_REPLACE_UNAVAILABLE=true` explicitly enables replacement
  after a definitive GPU-capacity rejection. A matching stopped pod and network
  volume must be verified first. Existing local-volume pods are never deleted.
- The launcher retains the old stopped pod and records the replacement ID.
  Dispatchers use the recorded ID rather than a hardcoded historical pod.
- Missing SDK volume metadata is checked through REST, not treated as an empty
  attachment. Unknown or mismatched storage blocks inference startup.
- Creation intent is saved before submission. An ambiguous error requires
  reconciliation; it never triggers a second paid request automatically.
- A reachable CPU recovery pod fails the GPU check before inference setup.
- State updates are atomic and private (mode 0600).

This removes dependence on one host, not all capacity limits: network volumes
are tied to a datacenter. A different region still requires an explicit copy.
Only compatible GPU/runtime combinations should be used for saved experiments.

## Costs and validation

At provisioning, the replacement API reported $1.59/hour; CPU recovery reported
$0.795/hour. Both run during migration. The new standard volume is approximately
$14/month at the published $0.07/GB/month rate. The old retained disk also keeps
its storage charge. These are rate estimates, not a billing receipt.

Targeted launcher/startup tests: **29 passed**. Base CUDA, ActionMesh initialization,
and SkinTokens CUDA/FlashAttention checks passed. One real boar SkinTokens
prediction and one real ActionMesh recovery completed with outputs retrieved and
verified locally. ActionMesh recovered 31 frames in 312 seconds. These inference
results validate the migrated runtimes; animation quality remains a separate review.

An explicitly borrowed GPU session can run both stages without stopping the
pod between them. It must validate the recorded running GPU and matching network
volume. Each stage records that shutdown is deferred to its owner; the enclosing
session remains responsible for the final stop. Ordinary dispatcher calls still
acquire a stopped pod and stop it afterward. Boar recovery artifacts are retained
under `/workspace/animagic/cases/boar_walk/actionmesh`, not only temporary storage.

References: [zero-GPU recovery](https://docs.runpod.io/pods/troubleshooting/zero-gpus),
[pod migration](https://docs.runpod.io/pods/troubleshooting/pod-migration),
[network volumes](https://docs.runpod.io/storage/network-volumes).
