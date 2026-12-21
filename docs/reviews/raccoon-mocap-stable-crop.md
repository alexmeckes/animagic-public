# Raccoon MoCapAnything: fixed video crop ablation

2026-09-15. **Do not adopt the fixed crop as the jitter fix.** The controlled test
has mixed foot results and fails its predeclared improvement gates. Preserve the
earlier bounded foot-smoothing candidate as the current comparison candidate.

## Intent and scope

The user authorized a test of whether our independently computed foreground crop
adds artificial image translation/scale changes. This is before-inference input
conditioning for nonhuman video reconstruction on the same raccoon. No character,
action, rig, material, checkpoint, semantic labels, reference, decoder, model
window or segmentation change. No inference smoothing, contact solve, skin repair,
new video or remote GPU/SkinTokens call.

Baseline: `experiments/out/raccoon_mocap_walk/`. Candidate:
`experiments/out/raccoon_mocap_stable_crop/`. Both raw geometric outputs contain
192 frames at 24 fps of the same walk and look-around. The earlier foot cleanup
is deliberately absent from both branches so it cannot hide the input effect.

The original padded crop width varies from 714 to 844 pixels; its largest
frame-to-frame relative width change is 1.69%, and its largest center step is
5.70 pixels. The test uses the union of every saved foreground mask, plus the
same padding rule, yielding a fixed 848 × 848 image. Mask containment is checked
on all 192 frames. Eight sampled pairs confirm visible paws, ears and tail remain
inside the crop. A full-clip union can make the animal smaller in some phases;
this scale tradeoff is declared rather than interpreted as pure denoising.

## Isolation and execution

One new video feature extraction and one complete inference call ran locally in
float32 on MPS. Existing BRIA masks were reused. The unchanged reference and T5
features are bitwise equal to the baseline; an audit of the actual padded model
batches finds **only `image_embed` changed**. The known-reference control from the
original experiment remains applicable because its model inputs were unchanged.
The script, source frames/masks, reference, rig and checkpoint hashes are frozen
before inference. No further crop or parameter sweep was run.

Both learned rotations and geometric decoding are retained. Both geometric
outputs use the original skin and material for the visible comparison. Camera
framing is identical between branches and widened for tail coverage.

## Results

The same saved distal paw surface regions from the smoothing trial are reused.
Jerk is the 95th percentile of third-difference surface motion at matched native
24 fps, normalized by body height. It is a temporal proxy, not motion accuracy.

| Paw | Jerk change with fixed crop | Walking range retained |
| --- | ---: | ---: |
| Front left | 9.9% worse | 94.9% |
| Front right | 4.5% better | 99.7% |
| Hind left | unchanged | 99.7% |
| Hind right | 19.9% better | 101.3% |

The mean of per-paw jerk ratios improves only 3.6%. The planned gate required
at least 10% mean improvement, no paw more than 5% worse, and each walking range
within 90–110% of baseline. The first two conditions fail. Pose changes are not
negligible: each paw patch's 95th-percentile displacement is 7.3–11.8% of body
height. Without 3D truth, those changes cannot be scored as accuracy gains.

Before geometric decoding, the predicted joint jerk changes by only -0.2% for
front paws and -3.1% for hind paws. After geometric decoding the corresponding
joint metrics change by +8.8% and -14.7%. This supports investigating temporal
rotation recovery as a distinct stage; it does not prove every jitter source is
in that stage. The learned-rotation branch also remains mixed.

## Decision and remaining work

Retain this as a failed improvement hypothesis, not a failed execution. Do not
change the shared crop default or replace the previous smoothed candidate. This
single fixed-union test does not rule out all crop/mask strategies, but it does
not support calling crop movement the main bottleneck for this clip.

The next bounded hypothesis is a quadruped-aware temporal rotation decoder on
the frozen original joint sequence, protecting stride range and checking paw
orientation separately from position. Keep this raccoon as the active target.

Skin, floor/contact, world root travel, loop closure and production export remain
unqualified. This experiment delivers comparison media and motion diagnostics,
not a newly accepted game asset. Visual inspection is sampled stills in both
views, with complete numeric sequence checks; no user acceptance is inferred.

Reproduce with `experiments/raccoon_mocap_stable_crop.py prepare`, inspect and
record `input-review.json`, then `run`. Render with
`experiments/render_raccoon_mocap_stable_crop.py` in Blender and package with
`experiments/package_raccoon_mocap_stable_crop.py`. Inputs/attempts are immutable;
use a fresh output directory for any new hypothesis.

Artifacts include `protocol.json`, `input-sheet.jpg`, `crop-measurements.json`,
`metrics.json`, `stage-metrics.json`, `render-audit.json`, `workflow-review.json`,
`comparison.mp4` and `comparison-half-speed.mp4`.
