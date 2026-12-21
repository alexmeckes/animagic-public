# Deckhand seam-aware processing and four-weight compression

This follows the [controlled SkinTokens test](salvage-skintokens-test.md). The
same saved prediction, 52-joint skeleton, original render geometry, direct source
run, timing, floor, evaluation regions and 21 challenge poses are frozen. There
are **zero new model predictions**. The output remains diagnostic and rejected
for deformation.

## What changed

The existing seam processor was parameterized for the deckhand. Edge-supported
coincident copies are joined on a separate rigging surface: 9,706 render vertices
become 5,132 rigging vertices, with 3,299 joined groups. Graph components decrease
from 725 to 20; all triangle positions remain identical. No point-contact welding
or render-mesh remodeling is performed. The input weights differ by at most
1.11e-16 after averaging these already-identical seam copies.

The remote control and seam candidate use identical voxel coordinates at resolution
196 and the same saved dense prediction. The ordinary control reproduces the
previous postprocessed weights **exactly**. The actual processing takes 2.71 and
2.13 seconds; the complete remote session, including startup/download, takes
251 seconds. GPU final state: **EXITED**.

The separate compression experiment keeps at most four of the eight largest dense
influences. It enumerates 162 possible supports of sizes one through four and solves
nonnegative, sum-one least-squares weights against **313 generic calibration poses**:
neutral plus each bone independently rotated +/-20 degrees around each axis.
These poses test encoding fidelity, not certified anatomical ranges. The saved run
and challenge poses are excluded from fitting. A tiny weight prior resolves
ill-conditioning; a candidate is kept only if its unregularized calibration error
improves. The export influence cutoff is included in that comparison.

Compression runs once per authorized seam group and copies the result back, so it
cannot give different weights to copies in that group. Ambiguous groups with
different input positions/weights are rejected. Raw and seam-processed dense targets
are optimized separately. The skeleton and motion are never optimized for strain.

## Results

All strain values measure edge-length change, not the fraction of damaged vertices.
Peak results can be sensitive to short edges; complete regional and p95 metrics are
retained in the JSON reports and checked alongside actual textured renders.

| Candidate | Maximum run strain | Left boot | Right boot | Maximum challenge-pose strain |
| --- | ---: | ---: | ---: | ---: |
| Previous raw top four | 398.50% | 398.50% | 113.81% | 155.85% |
| Calibrated raw four | 311.57% | 227.05% | 114.04% | 175.46% |
| Previous ordinary postprocess, top four, verified transfer | 575.48% | 152.60% | 86.59% | 316.76% |
| Seam-aware dense | 565.05% | 78.72% | 73.90% | 240.20% |
| Seam-aware top four | 564.84% | 78.72% | 73.90% | 240.19% |
| Seam-aware calibrated four | 564.71% | 78.72% | 73.90% | 240.20% |

**Seam continuity improves.** The previous processor produced >1 percentage-point
weight disagreement in 758 dense seam groups and 8.22% diagonal separation. The
seam-aware dense, top-four and calibrated-four candidates have zero weight
disagreement and zero measured separation across all 3,299 tested seam groups,
through both the run and challenge poses. This does not certify unjoined contacts
or the absence of self-intersections.

**Compression more closely preserves the seam-aware dense target.** On the held-out
run, maximum displacement from that dense target decreases from 0.789% to 0.143% of
the rest diagonal, and RMS decreases from 0.00663% to 0.00293%. On independent poses,
maximum error decreases from 0.248% to 0.0666%. These are fidelity improvements to
a target that still deforms badly; they do not establish a good bind.

**Raw compression has a meaningful regression.** The running boot improves from
398.50% to 227.05% strain, but the worst independent knee-bend edge worsens from
155.85% to 175.46%. Its raw dense reference reaches 108.00% in the running left-boot
region and 154.65% across all independent poses. Better calibration error and
lower average position error therefore do not imply uniformly better deformation.
This blocks promoting the compressor as a universal replacement for top-four.

**The dense bind is still the main remaining quality problem.** Seam-aware output
still stretches near the crotch by about 565% in the run. Compared with normalized
raw dense binding, it also increases worst arm/head-region strain to approximately
318%/382%, versus 92%/107%. The improved boots and closed seams do not outweigh or
hide those failures. No new default postprocessor is promoted.

## Export and visual review

Three textured candidates—calibrated raw four, seam-aware top four and seam-aware
calibrated four—are exported with the frozen BVH, then retain their neutral mesh
payload to prevent export-only vertex splitting. Each actual GLB is reimported and
rendered from the same two fixed cameras. Original texture pixels are checked
separately. Roundtrip results and hashes are in `export_report.json` and final
review decisions in `completion.json`.

The comparison uses exact 0.7-second source cadence. There are 85 animation keys
(two cycles plus closure); review videos omit only the duplicate closure sample.
A correct roundtrip and matching closure do not approve acceleration, contacts,
engine playback or subframe behavior. Acceleration and both boot strain gates
remain failing.

Codex reviews fixed running views and independent bend/landing pose sheets. The
seam-aware candidate closes the clothing tears visible in the previous voxel
output and gives cleaner boot deformation, while remaining visibly pinched in
other areas. Calibrated compression has much smaller visual differences than the
seam correction. Neither candidate is accepted for production; no user acceptance
is inferred and earlier rejected artifacts remain rejected.

## Artifacts and implementation

Local artifacts: `experiments/out/salvage_skintokens_seams/`.

- `trial_protocol.json`, `calibration.npz`: independent calibration and frozen
  source hashes; held-out run/probes never enter compression.
- `prediction_control.npz`, `prediction_seam.npz`, `surface.npz`, `voxels.npz`:
  actual paired remote processing results.
- `evaluation.json`: fixed-region deformation, continuity and dense-target error.
- `seam_comparison.mp4`: previous voxel processor, seam-aware top four, seam-aware
  calibrated four; two sides of actual exported assets.
- `compression_comparison.mp4`: previous raw top four versus calibrated raw four.
- `raw_fit4/animation/retained_mesh/animated.glb` and equivalent `seam_fit4/`:
  textured diagnostic assets. `seam_top4/` retains the compression control.

`experiments/pose_weight_compression.py` implements the bounded compressor;
`experiments/exp_salvage_seam_compression.py` declares calibration and evaluates
saved variants. `experiments/exp_skintokens_seams.py` now accepts explicit paths,
checks completed outputs belong to the requested prediction, and stops the pod
on completion/failure. It does not resample a model.

The full local suite passed 144 tests; after adding the completed-prediction guard,
all three targeted tests passed (145 distinct tests total). Coverage includes
motion-important low-weight influences, seam-copy preservation, rejection of
ambiguous groups, and rejecting the wrong cached character before GPU startup.

## Decision for the workflow

Keep seam/corner identity and evaluate influence compression against independent
poses. Keep local strain and continuity as separate requirements. Retain the
calibrated compressor as an experiment, with the raw knee-bend regression attached.
The next quality work should address dense binding around the crotch and upper
body on this fixed rig/motion, followed by another independent-pose check. Running
more model generations or reducing compression error further would not by itself
address the observed dense-binding failures.
