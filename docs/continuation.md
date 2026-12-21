# Fable continuation — September 9, 2026

## Latest fresh-character test: mountain goat

A newly generated, initially unrigged Hunyuan goat completed the full production pipeline on a rear-up/quarter-turn request at `4b19009`, with all production Python hashes frozen. The coarse rear-up transfers, but the source misses a clear quarter-turn and exported hoof/leg deformation, contact and ending checks fail. Status is `needs_review`; no per-animation fixes were applied. The existing GPU pod is stopped (`EXITED`). See [fresh-goat.md](fresh-goat.md), [results](fresh-goat-results.json), and `experiments/out/fresh_goat/review/comparison.mp4`. Reuse the saved request and clip; do not regenerate this first-run benchmark.

## Current continuation: automatic final motion gate

The shared concept pipeline now runs final exported-mesh QA for every animation, including cached concepts. See [motion-quality-workflow.md](motion-quality-workflow.md) for thresholds, summary schema, CLI exit code 2, limitations, and regression commands. `summary.export` is now approved GLB/Alembic only; `candidate_export` preserves review files. The contact solver remains opt-in; no repair loop or new cloud generation was run. The current jump still needs review.

**Latest front-paw review:** minimum-height contact was letting paws balance on an
edge. The optional contact policy now supports the terminal paw's sole surface
during sustained plants, fading out for toe-off, and protects the worst-distorted
paw edges in addition to average skin shape. A first sole-only prototype stretched
the far front paw more and was rejected; the guarded version reduces deformation
versus `e22ac57` on all four paws and makes sampled landing soles flatter. See
[sole-support.md](sole-support.md), its front close-up, and frozen regressions.

**Latest visual correction:** user review caught hind-paw crumpling during jump
transitions. The contact solver had been trading skin shape for floor clearance:
free ankle/toe twisting plus a fixed, sunken body height. The optional policy now
uses leg bend planes, terminal-paw angle limits, paw-edge shape constraints, and
a small upward body-height correction while grounded. Extra hind-paw edge-length
deformation falls about 61% on this cached jump. Airborne poses stay unchanged;
their pre-existing deformation remains. See [paw-deformation.md](paw-deformation.md)
and the close-up comparison. Original run/contact outputs remain archived.

**Latest contact correction:** the cached hard jump now has an opt-in leg-only
contact cleanup, a fixed-camera floor comparison, and regressions on walk-to-stop,
fox Walk/Run, biped Walk, and exact-track fox motion. Paw sinking and ending root
drift improve; the strict full-second stop and known-motion fidelity gates still
fail. `cleanup='contact'` is available but the default remains `lock`. Preserve the
frozen first run. See [contact-cleanup.md](contact-cleanup.md) and its result bundle.

**Newest generalization test:** one new crouch–jump–land–recovery video completed
through the frozen production pipeline on the existing Hunyuan raccoon, with no
motion-specific tuning. The jump is recognizable from source/opposite/front views,
but ground clearance and the final settled-stop checks fail. Export round-trip
passes for all 192 poses; the GPU is stopped. This is a partial motion-quality pass,
not proof of generalization to arbitrary actions. See [hard-jump.md](hard-jump.md)
and its eight-second comparison. Preserve this first result before changing settings.


**Latest playback work:** the accurate fox reconstruction now has a validated
17-frame walking loop (1.4167 seconds), replacing the stuttering 21-frame excerpt.
Pose, foot phase and velocity match at the selected boundary. Loop GLBs start at
zero, retain one closure key and omit that duplicate from the video. New
`--playback loop|one-shot` generation intent and `check-playback` diagnostics make
cycle/settled-ending requirements explicit. Generation intent alone is not validation;
production clips are not automatically trimmed. See
[playback-boundaries.md](playback-boundaries.md) and its comparison video.


**Current diagnostic:** exact 2D tracks exposed a solver-objective problem. Current
penalties still leave 1.21% vertex error with two cameras and 1,000 iterations.
Removing the motion penalties reaches 0.011% with all queries retained, or 0.021%
with the original masks. Foot cleanup worsens the nearly exact result to 0.201%.
The rig can represent the reference; the next priority is objective calibration and
contact cleanup, followed by noisy-track regressions. See
[exact-track-diagnostic.md](exact-track-diagnostic.md) for the controlled comparison.
No production defaults changed and no new cloud work was needed.


**Newest experiment:** the controlled fox SV4D benchmark completed generation,
tracking, shared reconstruction, cleanup and export. Four generated views reduce
overall 3D error by 31% (2.338% → 1.615% of mesh diagonal), but hidden-limb error
improves only 1.8%, and hidden hind-leg error worsens. No hidden hind-leg queries
survive initial correspondence. Reversing generated timing removes the overall
gain; a real opposite view gives much stronger hidden-leg improvement. The next
step is semantic foot/knee correspondence, then repeating these controls. No
production defaults changed; the GPU is stopped. See
[sv4d-fox-benchmark.md](sv4d-fox-benchmark.md) for the review video and limitations.
The earlier [raccoon SV4D trial](sv4d-trial.md) remains qualitative.

**Latest continuation:** the fresh Hunyuan raccoon completed the full pipeline, then received
an isolated walking-specific completion experiment for its nearly invisible far legs.
The far hind stride increased from 56% to 95% of the visible hind stride, with floor and
body-side constraints. Body/near-leg rotations and the motion after 5.4 seconds are preserved.
This is a plausible-motion candidate, not ground-truth recovery or a production default;
neck/shoulder distortion remains. See [far-leg-completion.md](far-leg-completion.md).
The GPU pod remains stopped. See [fresh-raccoon.md](fresh-raccoon.md) for the original full run.
The preceding [shared-path diagnostic](shared-validation.md) established fox production
parity and exposed a biped gait regression; 27 software tests passed, but that motion
benchmark failed. [hinge-refinement.md](hinge-refinement.md) records the earlier hinge fix.
The sections below preserve the initial recovery and first experiment.

## Working directory and recovered state

The original working project is `/path/to/animagic`.
Use that directory for commands: manifests and asset references use relative `runs/` paths.
`/path/to/animagic` is a separate clean checkout fetched during initial review.
It does not contain the original run data or environment. No original files were moved.

Both checkouts started at `6a46b1e`. The Downloads checkout was clean before this continuation;
new work is on `codex/recover-motion-baseline`. It contains the existing Python environment,
generated dog asset, and approximately 1.5 GB of run artifacts, including raw tracker outputs,
ground-truth vertices, intermediate solves, and exported previews. Credentials remain in their
existing ignored files.

The last experiment was the split-screen second-view attempt in `runs/fox/split/`.
The README records its failure to maintain synchronized motion, so it was not adopted.
The latest successful single-view Omni clip is:

`runs/fox/concepts/the-fox-trots-forward-then-halts-and-looks-aroun--side_high--tex/`

Its saved manifest records an eight-second clip and approximately 234 seconds across video,
tracking, IK and skeletal export (36 / 92 / 83 / 23 seconds). This is a recorded run, not a
new latency benchmark, and excludes character preparation. It is faster than the README's
general 15–25 minute estimate. Its cleanup report records 0.039% of mesh diagonal per frame
of planted-foot slide after locking; these are inferred contacts, not external ground truth.

Sampled source/output frames were inspected and saved to
`runs/review_2026-09-09/fox_contact_sheet.jpg`. This inspection is not a full animation or
multi-angle quality review.

## First fresh experiment: missing versus rejected observations

The colour filter and duplicate-track rejection mark bad observations invisible. The IK solver
then gives all invisible observations a 0.3 weight, including those explicit rejections.
Weak guidance through occlusion can be useful, but a match rejected for being on the wrong
part is a different kind of evidence. This motivated an A/B experiment, not an assumption
that zeroing those observations must improve quality.

Raw pre-filter tracking outputs preserve enough information to recover the distinction:
an originally visible observation that becomes invisible in the final track file was rejected.
The experiment checks query order and coordinates before comparing masks. It holds the cached
tracks, initialization, 300 iterations, and two-pass settings fixed. It does not repeat
re-seeding or tracking, and does not include foot-lock cleanup.

| Benchmark | Existing pass 1 | Existing pass 2 | Rejections zeroed, pass 1 | Rejections zeroed, pass 2 |
|---|---:|---:|---:|---:|
| Fox Walk | 2.460% | 2.207% | 2.410% | 2.281% |
| Fox Run | 3.947% | 4.418% | 4.016% | 4.308% |

Values are ground-truth vertex error as a percentage of bounding-box diagonal; lower is better.
The rerun existing baselines reproduce the saved results. The masked second pass worsens
Walk by 0.074 percentage points and improves Run by 0.110 points. This is mixed evidence:
do not enable hard rejection globally on the strength of this experiment.

Explicit rejections occupy 20.2% of Walk observations and 19.6% of Run observations, accounting
for 8.6% and 9.5% of the first-pass observation weight. The latest Omni clip has 17.0% rejected
observations, accounting for 8.2% of that weight. These weight shares are not gradient shares.

The larger finding is that pass 2 itself improves Walk but worsens Run. Pass 2 combines
outlier reweighting, a learned hinge constraint, and a fresh optimization; this experiment
does not identify which component causes the Run regression.

Reproduce locally without cloud calls:

```sh
cd /path/to/animagic
.venv/bin/python experiments/exp_rejected_tracks.py
.venv/bin/python -m pytest -q
```

Full results and candidate BVHs go to `experiments/out/rejected_tracks/`.
The compact record is [rejected-tracks-ab.json](rejected-tracks-ab.json).
All 15 tests pass, including a new check that a masked corrupted observation cannot pull
the pose through the visibility floor. The solver's observation mask is optional; existing
production callers retain their original behavior.

## Recommended next slice

Continue from the recovered baseline. The current evidence does not justify a pipeline rewrite.

1. Ablate pass-2 reweighting and hinge constraints separately, including a same-objective
   second solve, to isolate the Run regression. Compare vertex/rotation errors, gait phase,
   and foot-slide after cleanup. Preserve both Walk and Run as regression cases.
2. Render candidates from a held-out angle as well as the source camera. Good reprojection
   does not establish good 3D motion, and the current previews primarily show the fitted view.
3. Investigate motion priors for poorly observed limbs only after separating evidence quality
   from refinement behavior. A half-cycle mirror prior must be conditional on periodic motion
   and inferred gait: the ground-truth Run is a bound, so hardcoded alternating legs would be wrong.
4. Add a different body plan with known motion before choosing global defaults. Keep generated
   clips for qualitative transfer checks; they have no ground-truth 3D motion.

Longer-term architectural direction: use the video to supply action, timing, and visible motion;
use explicit skeleton/contact constraints and confidence-aware priors to complete missing 3D
motion. Evaluate that completion independently of matching the source image. Keep unsuccessful
tracking distinct from evidence that motion requires nonrigid deformation.
