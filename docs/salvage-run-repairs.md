# Salvage run repair pass

The retained result is an improved **needs_review** run loop. It is not a fully
qualified rig or a game integration. All work reused local assets and saved
motion; no new generation, tracking or GPU work was requested. The original
Salvage `crew_pear.glb` is byte-for-byte unchanged.

## Deliverable and review

Evidence root: `experiments/out/salvage_run_pilot/final_repair_smooth/`.

- `Salvage_Run.glb`: standalone textured skeletal run with repaired weights.
- `run.bvh`: corresponding motion and explicit closure key.
- `review/comparison.mp4`: six repeats, balanced input stride above left,
  repaired front above right and both repaired side views below.
- `review/contact_sheet.png`: eight reviewed phase samples.
- `manifest.json`: source/output hashes, preservation, deformation/contact
  measurements, limitations and authoring hashes.
- `quality/report.json`, `subframe_quality.json`: actual GLB inspection at
  72 and 144 samples per second.
- `authoring/`: snapshots of the local repair scripts.

The neutral repaired rig is `../skin_refined/rigged.glb`, with extracted
`rig_data.npz` and a static `weights.npz`. Use this skin with the run; swapping
the motion alone onto the untouched source skin will reintroduce deformation.
Other clips, including the original walk, require validation on these weights.

## Repairs made

The skin pass routes independently solved limb-helper influences to primary
segments, broadens elbow transitions and repairs crotch weights that crossed
between legs. Surface adjacency and welded seam copies guide the repair.
The final static weight fit uses 52 poses from the saved run and contact trial,
retains at most four influences, and fixes the lower boots to their foot bones.
Upper-body attachments stay on their existing bone support; a weight-only
limb classifier had included stray leg influences on the upper torso and was
corrected to include a spatial bound. That failed trial is not the deliverable.

Source frames 114–142 supplied the 28-frame stride. A four-harmonic fit makes
the local motion periodic; the contact solve jointly adjusts primary legs and
root placement using inferred stance intervals and common forward belt speed.
It preserves in-place forward foot travel instead of locking it to a stationary
world. A periodic spline export at 72 fps smooths the interpolation, and a small
periodic root-height envelope removes the observed between-key floor dip.

The animation lasts **1.1667 seconds**: 84 playback frames at 72 fps, plus a
matching closure key. It begins at time zero. The preview omits the duplicate
closure sample; it does not add a held frame or the initial T-pose transition.
The before panel repeats the same source stride and therefore still contains
that input stride's uncorrected seam.

## Measured result

These are local edge strains in the same regions defined on the original skin,
comparing the chosen input stride with the final reimported export. They are not
whole-limb stretch percentages.

| Region | Input peak | Repaired peak |
| --- | ---: | ---: |
| Left arm | 172.95% | 47.59% |
| Right arm | 152.43% | 65.26% |
| Left leg | 141.15% | 61.52% |
| Right leg | 315.60% | 87.01% |

Extreme deformation is substantially reduced. It is not eliminated: arm
maximum per-frame 95th-percentile strain rises from about 16% to 20%, while the
leg values improve from 42/49% to 26/30%. This is a redistribution and reduction
of extreme strain, not a claim that every edge improves.

The stance diagnostic estimates a belt speed of 0.744 model units/second,
approximately 1.48 m/s at the game's 1.70 m character height. This is inferred
gait speed, not a new controller setting. Belt-compensated peak slip on core
stance intervals is 2.06% and 1.93% of mesh diagonal/second, below the existing
5% slip threshold. Left/right sole spread in those intervals is 1.25%/0.92%,
against a 1% threshold. These selected core-stance diagnostics do not replace
the quality system's broader inferred contact intervals.

## Validation and remaining limits

At exported key rate, finite motion, floor clearance, acceleration, surface
continuity, correspondence, export roundtrip, animation presence, zero-time
origin and loop seam pass. The 144 fps check also passes floor clearance and
loop seam, but flags acceleration at 2717% of diagonal/second² against 2000%.
The delivered interpolation is therefore not certified against that denser
acceleration check.

Both inferred paw regions still fail absolute strain and sole-spread gates.
The default stationary-world slip checks also fail on the in-place animation;
controller-space diagnostics are reported separately rather than suppressing
those failures. No threshold or approval policy was relaxed, and the candidate
was not copied into approved exports or into the Salvage game project.

The neutral skin patch preserves geometry, normals, UVs, indices, materials and
image bytes exactly. The actual animated export preserves indices, UVs,
materials and image bytes; maximum position component roundoff is 3.28e-7 and
normal component change is 0.000509. The file does not claim byte-identical
vertex attributes after Blender re-export. Skin sums differ from one by at
most 1.05e-7. The existing test suite passes: **88 tests**.

The next production check is visual approval of this run and targeted review
of the remaining elbow/hip/ankle strain and sole tilt. Validate the repaired
skin on other suite clips before using it as a shared character rig. This
experiment is asset-specific; its bone names, bounds and motion priors are not
a validated universal repair policy.
