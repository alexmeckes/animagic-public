# Final motion quality is part of every concept

This page specifies the **automated technical checks**, one part of the
[animation workflow](animation-workflow.md). Source/action review, whole-body
skeleton review and final visual acceptance are separate evidence. Record them
using the [review template](templates/animation-review.md) and hash-bound shared
review records described in [the pipeline update](pipeline-restart.md).

The shared pipeline now runs `quality` after exporting the selected representation. Routing still chooses skeletal versus vertex cache using fit error; that choice no longer counts as motion approval.

Every completed `animagic concept` invocation reimports the selected GLB and, for vertex-cache delivery, Alembic. It bakes every delivered frame at the delivery FPS, compares against the pre-export vertices, and evaluates the resulting mesh. Earlier cached stages cannot skip this gate. No new video, tracking, cloud job, or repair sweep is needed for quality inspection.

## Result contract

- `summary.technical_status`: `passed` or `needs_review` for automated export checks.
- `summary.status`: `passed`, `needs_review`, or `rejected`, including rig eligibility and current workflow reviews.
- `summary.technical_export`: GLB/Alembic files eligible under the numeric export checks.
- `summary.export`: populated only with rig/technical eligibility and matching source, motion, deformation, playback, engine and visual reviews.
- `summary.candidate_export`: all candidate files, including BVH, previews, and source video, retained for review.
- `summary.quality.report`: detailed JSON with input hashes, policy values, per-paw measurements, failing frame indices and worst-frame timestamps.
- `summary.playback.validated`: actual boundary check result, independent of other failures.
- CLI exit code **2** means the candidate needs review. Operational errors remain errors.

Consumers that used `summary.export` to find technically unchecked files must use `candidate_export` for that purpose. BVH remains available there; the gate does not claim an independent BVH consumer roundtrip. The manifest's `export` stage records candidate creation; use `technical_status` for numeric eligibility and `workflow` for the review evidence behind final acceptance. Starting a new check clears previous summary technical approval before inspection. Explicit visual rejection remains in the review history and cannot be cleared by a technical recheck.

The output files remain in their existing directories. A technical `passed` result covers these automated checks only. Final `summary.status: passed` additionally requires recorded reviews; it is not an automatic artistic-quality judgment.

## Checks and initial policy

Distances use the **world-space rest-mesh diagonal**, including rigs with armature scale. The initial values are conservative review triggers, frozen before running the six saved cases; they have not been tuned to make those candidates pass.

| Check | Review trigger |
| --- | --- |
| Finite motion and rig correspondence | Invalid frames or incompatible vertex topology |
| Whole-mesh floor penetration | More than 0.05% of diagonal |
| Per-paw absolute edge strain | More than 25% stretch/compression from rest |
| Additional edge change from pre-cleanup solve | More than 5% of rest edge length, when that solve exists |
| Near-ground sustained paw slip | More than 5% of diagonal per second |
| Sustained sole height spread | More than 1% of diagonal |
| Abrupt per-vertex acceleration | More than 2000% of diagonal per second squared |
| Export roundtrip | More than 0.01% of diagonal, missing action, or missing/incompatible expected bake |
| One-shot ending | Any vertex exceeds 1% of diagonal per second during the full final second |
| Loop seam | Delivered interval's seam step/acceleration exceeds 1.5× interior p95, with a 0.1% diagonal floor |

Loop validation checks the delivered interval; it cannot pass by finding a better subsequence somewhere inside it. A duplicate closure endpoint is handled explicitly. Loop GLBs must also start at time zero; the current concept exporter produces ordinary clips with a leading key offset, so declaring loop intent alone cannot approve one. Use the existing measured loop-building workflow before loop delivery. Missing playback intent requires review; declare `--playback loop` or `--playback one-shot` on new concepts.

Paw regions and floor are inferred from the prepared rig. Contact intervals depend on height and duration, not low horizontal speed, so a sliding foot is not excluded from the slip check. Airborne paws are exempt from sole-support checks. These assumptions can misclassify unusual anatomy, toe-first landings, slopes, intentionally sliding motions, or squash/stretch. Review the contract before changing a threshold. Anatomical joint limits, self-intersection, source-video fidelity, and semantic action correctness remain unmeasured. One-shot checks currently require the tail to settle too; idle-tail allowances need an explicit region contract.

## Local recheck and regression workflow

From the repository root:

```sh
.venv/bin/animagic check-motion runs/<character>/concepts/<slug>
# Supply an explicit boundary intent for an older concept:
.venv/bin/animagic check-motion runs/<character>/concepts/<slug> --playback one-shot
.venv/bin/pytest -q
.venv/bin/python -m experiments.check_motion_quality
.venv/bin/python -m experiments.check_motion_quality_roundtrip
```

`check-motion` does not construct video providers or GPU backends. An intent override is recorded in the summary/report; it does not rewrite the saved generation prompt. Older vertex-cache exports without an expected-bake reference require review until that reference is restored or the export is rerun.

Before promoting any cleanup change, run the frozen raccoon jump/walk-stop, fox walk/run, biped, and exact-track cases, retaining their existing fidelity comparisons. Improving these gate metrics does not waive a ground-truth fidelity regression. Then reimport the proposed export and inspect both sides at the reported failure frames.

Automatic motion repair is deliberately **not enabled**: the current contact solver still regresses some saved cases. A failed candidate stops at review; it does not trigger repeated generation or silently change animation timing. Once a targeted repair passes the regression suite, it can be added behind a one-attempt budget and the same complete post-export gate.

## Verification for this change

- The original raccoon jump was rechecked through both the new CLI and the shared cached production path. Both retained the candidate and withheld approved exports. Its GLB roundtrip passed while floor, paw, and ending checks failed.
- All six cached experimental cases remain `needs_review`, including the latest guarded jump. These are mesh diagnostics, separately labeled from export evidence.
- A 12 FPS skeletal fixture and a 12 FPS morph/Alembic fixture passed actual export/reimport checks. The latter moves briefly and then holds, exercising animation timing as well as the final stop. A separate zero-origin loop fixture checks proper closure timing.
- **57 tests passed.** Unit coverage includes a single damaged opposite-side paw, unchanged bad input, a non-sole vertex below ground, sliding contacts, airborne support exclusion, invalid topology, incomplete loops, FPS roundoff, interrupted/stale approval, inspection failures, and CLI exit status.

See `experiments/out/motion_quality_workflow/` for detailed local artifacts and `docs/motion-quality-results.json` for the compact recorded evidence.
