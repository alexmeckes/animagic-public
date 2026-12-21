# Salvage: shared MoCapAnything pipeline integration

The integrated route reproduces the frozen learned predictions **exactly** and
the earlier minimum-swing geometric motion to numerical precision. This is a
successful software integration check, not a better fall or a qualified skin.

## Intent and controlled change

Novel-motion video reconstruction on the same Salvage deckhand and five-second
natural-fall source. Reuse the conditioned SkinTokens binding from
`runs/salvage-conditioned-tumble/rig/`. Its character manifest records passthrough
preparation because that earlier prediction was imported; this integration did
not sample a new SkinTokens rig. Actual services: local MPS float32 DINO/T5 and
MoCapAnything, NumPy/SciPy decoding, Blender export and reimport. No remote GPU,
new video, donor motion, new rigging or skin repair.

Hypothesis: moving the tested input adapter and decoder into a shared route
preserves their outputs, source timing and diagnostic-only review status. Budget:
one complete learned inference on the saved video, with local export/check retries
permitted without repeating it. The immutable baseline is the three-quarter-
reference trial's raw prediction and the later geometric trial's saved prototype.
`experiments/out/mocap_pipeline_integration/protocol.json` freezes these inputs.

The source is the same 120-frame/24-FPS AI clip. Conditioning uses its saved
64-frame/12.8-FPS black-matted derivative, with the exact three-quarter neutral
RGBA reference and matching camera. Outputs remain root-relative, in rig units,
with a one-shot prone finish intended. Hinge roll, pose-memory expansion, contact
cleanup and endpoint fitting are disabled.

## Implementation and validation

The route is `concept --motion mocapanything`, configured by a JSON runtime/input
contract. It separates `inputs`, `features`, `predict`, `decode` and `skeletal`
attempts; hashes control reuse and old attempts remain available. Unit integration
tests confirm that changing the selected decoder or retrying export does not
call inference again, and that numeric eligibility cannot supply missing reviews.
The isolated worker imports lightweight geometry helpers without requiring the
CLI's Pydantic environment. An initial import failure exposed this dependency;
it was corrected before any neural prediction. The failed attempt/log is retained.

| Measurement | Result |
| --- | ---: |
| Learned position maximum difference from saved baseline | 0 |
| Learned 6D-rotation maximum difference | 0 |
| Geometric joint maximum difference from saved prototype | 2.50e-15 rig units |
| Geometric rotation-matrix maximum difference | 1.44e-14 |
| Actual posed-mesh roundtrip maximum corner error | 6.94e-7 rig units |
| Output samples / rate / preview duration | 64 / 12.8 FPS / 5 seconds |

The shared exporter previously rounded 12.8 FPS to 13. Skeletal export, preview
encoding and reimport now preserve fractional rates. This is tested with an
actual GLB whose reimported key range is frames 1–64 at 12.8 FPS.

GLB export splits two vertices: 9,709 before export, 9,711 after. The 9,862 triangles
retain corresponding corner order. Comparing every corner across all 64 frames
shows the surface roundtrip is accurate. The new comparison handles this case
without nearest-position matching and without bypassing the separate rig/weight
correspondence failure. Missing coverage, damaged split copies and incompatible
corner layouts do not become successful comparisons.

The 1.53-second model-forward timing excludes feature extraction, model loading,
process startup and Blender. Runtime versions are checked by the final pipeline
preflight; this is not a RunPod/CUDA deployment or an end-to-end startup benchmark.
The completed live trial used the saved black-matted preprocessing path.
RMBG and supplied-mask inputs are implemented but are not newly qualified by it.

`experiments/audit_mocap_pipeline_integration.py` reproduces the saved-output
parity and preview-duration audit without inference. Full-suite and targeted
test results are retained beside the protocol: **185 tests passed** in the final
full-suite run. Known authored pose/mesh controls
from the [geometric decoder trial](salvage-geometric-decoder.md) remain supporting
evidence; they were not regenerated or presented as a new animation test.

## Review and decisions

Codex agent, 2026-09-12. Inspected the integrated eight-phase skeleton sheet with
source and alternate view, plus an actual skinned preview frame near impact at
2.2 seconds. Normal/slow skeleton videos and a normal mesh preview were generated;
normal preview frame counts and durations were decoded. Continuous or target-engine
playback was not reviewed. Current decisions and artifact hashes are recorded in
the concept's shared `reviews.json`/`workflow.json` and the experiment's validation.

| Stage | Decision |
| --- | --- |
| Input/inference/geometric integration parity | accepted technically |
| Fractional timing and surface export roundtrip | accepted technically |
| Original rig qualification | needs_review; diagnostic override recorded |
| Whole-body fall and visual fidelity | rejected for delivery |
| Rig/weight correspondence after export splitting | needs_review |
| Root trajectory / reliable contacts / skin readiness | not recovered or not_checked |
| One-shot ending | fails current shared playback check |
| Engine / generalization | not_checked |

Observed evidence is the exact saved inputs, model outputs, exported surfaces and
source images. Video joints/depth, silhouette recovered from the black composite,
camera applicability and leaf orientation are inferred. True hidden motion, hand/
head orientation, floor and world root motion remain unknown. Initial far-arm
spread and landing limb/head errors persist. The shared checks also retain ground,
acceleration and correspondence failures; integration cannot relabel them as good
motion. There is no new user acceptance or default promotion.

## Reproduction and next use

The local test configuration lives at
`experiments/out/mocap_pipeline_integration/config.json` and references existing
local model assets. The guide and portable example live in
[the pipeline documentation](../mocapanything-pipeline.md).

```sh
animagic concept salvage-conditioned-tumble 'Natural fall pipeline integration' \
  --motion mocapanything \
  --mocap-config experiments/out/mocap_pipeline_integration/config.json \
  --source-video experiments/out/salvage_goofy_fall/reference.mp4 \
  --playback one-shot --allow-unqualified-rig
```

This is now a usable integration point for the next controlled full-flow test.
Fresh SkinTokens preparation remains a separate action and must pass its own
qualification. A new GPU motion run needs a changed input/inference hypothesis;
repeating this exact fall cannot establish a quality improvement.
