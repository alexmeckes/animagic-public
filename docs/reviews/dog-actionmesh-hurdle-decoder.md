# Hurdle decoder overlap: frozen motion comparison

Motion path: novel-motion video reconstruction on the existing beagle hurdle
source. This is a raw ActionMesh test, before original-mesh transfer, rig fitting
or SkinTokens. The foreground-crop baseline and its user-reported tail/hind-leg
regression remain immutable.

## Controlled change

`experiments/run_hurdle_decoder_gpu.py` wraps only the upstream mesh-decoding
method. The original pipeline still performs preprocessing, anchor generation and
Stage I motion generation once, with seed 44, 31 frames, denoiser stride 15 and
unchanged default quality. It saves the native anchor and exact latent tensors
before decoding. Each decoder branch receives a fresh deep copy of the initial
mesh bank; latent byte hashes are checked before and after both branches.

The only changed configuration field is `sliding_window_autoencoder`: 15 versus
8. The worker checks the installed pipeline against the saved baseline code hash
before model loading and archives the installed storage, scheduling and mesh I/O
code with the resolved configuration. This is a diagnostic experiment, not a
change to production defaults. Changing stride also changes the window context
and normalized target times; this tests that decoder setting, not an isolated
causal intervention on anchor geometry alone.

## What overlap actually does

Upstream `MeshBank.update` defaults to `replace=False`: overlapping frames keep
the first mesh written. Extra overlap does not average multiple reconstructions.
For 31 frames and a 16-frame context, the actual scheduling helper yields:

| Branch | Anchor → window end | Newly retained frames |
| --- | --- | --- |
| Default | 0 → 15 | 1–15 |
| Default | 15 → 30 | 16–30 |
| Overlap | 0 → 15 | 1–15 |
| Overlap | 8 → 23 | 16–23 |
| Overlap | 15 → 30 | 24–30 |

The candidate can therefore test an earlier anchor for frames 16–23. It cannot
repair the first-window tail curl or crouch. It also returns to the same frame-15
anchor for the ending, so do not infer that an improved middle section will fix
the final stance. This limit was recorded before inference.

## Evidence and review

Artifacts live in `experiments/out/dog_actionmesh_hurdle_decoder/`. The protocol
records input hashes, prior baseline hashes, settings and limitations. The run
retains motion latents and anchor for future decoder-only experiments without
regenerating Stage I. Both outputs use identical fixed cameras and lighting for
all 31 poses from both sides and a three-quarter view. The measurements compare
historical replay parity, paired vertex displacement, fixed tail/hind-foot surface
regions, front-foot pairing and whole-mesh strain. Surface regions are descriptive
patches, not recovered anatomical joints or calibrated 3D source truth.

## Result: partial geometry gain, failed complete animation

One successful GPU job ran both branches. The default output matches the prior
foreground baseline **exactly**, including every vertex and face. Both decoder
branches have the same opening mesh and unchanged latent byte hashes. Only frames
16–23 differ; frames 0–15 and 24–30 are byte-identical between branches.

Across frames 16–23, mean per-frame regional edge absolute log-strain p95 falls
39.0% for the tail, 48.5% for the positive-X hind patch and 43.4% for the negative-X
hind patch. These summarize deformation descriptors, not percentage improvements
in anatomical accuracy. At frame 20, the positive-X hind patch's fraction of
triangles below one tenth of rest area falls from 12.1% to about 0.3%.

All 31 poses were inspected as ordered sheets from both sides and a three-quarter
view, with an enlarged frame-20 comparison. The candidate retains a single tail
and fuller hind feet during the changed section. Paw shape remains imperfect;
front-paw/chest artifacts and the insufficient crouch are unresolved. The opening
and crouch do not change, including their previously reported failures.

The final-window return to frame 15 restores the damaged tail/feet at frame 24.
At the 23→24 transition, tail p95 vertex movement / opening height rises from
0.0401 to 0.1949 (4.9×), and the two hind patches rise from 0.0325 to 0.0982 and
0.0118 to 0.0805. The whole-mesh value rises from 0.0364 to 0.0682. The initial
15→16 step also grows, including tail 0.3110→0.3539. These are transition
measurements with matching source timestamps, not a universal stutter threshold.

**Decision:** preserve the overlap result as causal evidence that decoder choices
contribute to this damage; reject it as a complete animation and keep stride 15
as the unchanged upstream default. No transfer or SkinTokens fit followed. The
first-window curl cannot be attributed solely to a handoff, and this trial does
not prove that Stage I latents are otherwise correct.

## Saved artifacts and next bounded hypothesis

- `comparison-x.gif` / `.mp4`: source, default, overlap at original timestamps.
- `comparison-minus_x.*` and `comparison-quarter.*`: opposite and quarter views.
- `all-poses-*.jpg`: all 31 poses from each view; raw recovered surfaces.
- `checkpoint/motion-latents.pt`: exact tensors, timestamps and dimensions,
  successfully loaded back on CPU and checked against all 31 original item hashes.
- `checkpoint/anchor-native.npz`: anchor vertices/faces in native coordinates.
- `measurements.json`, `workflow-review.json`, `validation.json`: paired geometry,
  transition checks, hash-bound agent review, inherited user rejection and limits.

The next test should reuse this checkpoint and change overlap assembly: retain a
cleaner overlapping reconstruction before it becomes the next window's anchor,
rather than automatically keeping its first, damaged version. Measure both the
new transition and all affected crouch poses; later reconstruction is not always
better. This is a proposed test, not a verified repair, and it subsequently failed in the [refreshed-anchor test](dog-actionmesh-hurdle-reanchor.md).

The 13 remote manifest files were retrieved and hash-verified before shutdown.
All three MP4s decode completely; GIF repetition is for inspection, not loop
qualification. The dedicated pod ended EXITED after 989 seconds. Worker model
loading took 258.5 seconds after imports; the paired prediction/decoding phase
then took about 289 seconds. Default decoding took 21.5 seconds and overlap
31.9 seconds. Startup/import/storage costs remain a separate performance issue.
