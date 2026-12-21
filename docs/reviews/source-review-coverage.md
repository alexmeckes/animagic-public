# Explicit source-review coverage

The coverage guard catches the saved TypeSafe false-support case: **supported →
unknown** when the ending hold has no recorded, requirement-specific coverage.
A separate inspection of all 25 source frames from 4.0–5.0 seconds finds a standing
dog with visible tail movement. The strict original “motionless” ending requirement
is therefore contradicted in that new review. These are distinct records; the
original TypeSafe response and earlier source review remain unchanged.

## Change and placement

`animagic/source_coverage.py` is a reusable, opt-in helper beside source review,
before a decision to spend on motion recovery. It consumes an explicit requirement,
source hash, frame rate, frame indices, observable channels, scope and review method.
Reviewer entries identify exactly which frames and channels were inspected, with
reviewer identity, observation text and hashes for their evidence artifacts.

Examples of separate channels include `standing_pose` and `temporal_stillness`, or
near paw, far paw and floor reference. Merely returning to standing does not cover
stillness; seeing a near paw does not cover an occluded far paw. Channels describe
what was inspected, **not whether it passed**. Coverage can be complete while the
requirement is contradicted.

The helper requires every requested frame/channel pair. It does not substitute an
overall coverage percentage, merge disjoint channels into false full coverage,
convert 6 fps indices to 24 fps implicitly, or treat a 2D view as physical 3D contact.
An `every_frame` contract cannot skip interior frames. A `declared_samples` contract
is explicitly limited to those samples and must not be reported as continuous review.
The author must choose the required interval and channels before interpretation;
the code cannot tell if that contract was too weak or the metadata was fabricated.

Positive semantic advice becomes unknown if coverage is incomplete. Negative or
conflicting advice is retained for review: a counterexample may be observed without
checking the whole clip. Stale source bytes invalidate current advice while preserving
the raw verdict in history. Every outcome remains `needs_review`; the helper never
accepts an asset, dispatches a GPU run or changes persistent rejection.

This is **opt-in**, not a new interceptor in production generation/dispatch. The
existing `animagic/workflow.py` acceptance mechanism remains authoritative. The
review template now asks for these fields so subsequent reviews can supply them.

## Test and actual source inspection

Frozen protocol: `experiments/out/typesafe_source_coverage/protocol.json`.
Result directory: `experiments/out/typesafe_source_coverage/20260917T105450345051Z/`.
Replay script: `experiments/review_source_coverage.py`.

- Reused the original `h04_bow_hold_unreviewed` TypeSafe response, with its saved
  hashes and probabilities. No API call, prompt change or relabeling.
- The legacy review has no explicit final-interval stillness observation. Coverage
  is unestablished, so its raw support is withheld. This does not claim the original
  reviewer never looked at the frames.
- Before reinspection, declared frames 96–120 at 24 fps and the original source
  prompt's “standing motionless for the last second” criterion.
- Reviewed all 25 frames in chronological order, five columns left to right then
  top to bottom, in `ending-sheet.png`. The standing posture persists, but the tail
  angle and tip position visibly change. Recorded a new Codex review with complete
  coverage of the two declared channels and a contradicted verdict.
- Sheet tiles are 320 pixels wide. Subtle motion below that resolution, normal-speed
  playback, hidden contacts and physical 3D support remain unqualified. The inspected
  artifact is the source video, not the dense transfer or SkinTokens animation.
- The first sheet command failed because this ffmpeg lacks `drawtext`; the sheet
  was generated without text. Frame order is recorded explicitly in the review.

A natural tail movement could be acceptable under a future relaxed ending contract.
This test does not silently change the existing prompt into “standing with minor
secondary motion,” and it does not propose regenerating the source solely for that.

46 tests passed across coverage, the source-review pilot and workflow acceptance.
They exercise missing phases/channels, endpoints-only coverage, wrong fps/scope/
method/requirement/source, stale evidence, malformed indices, disjoint-channel
coverage, preservation of negative advice, and no acceptance from a positive result.

This removes one known false support through code. It is not a new TypeSafe accuracy
result, a fresh held-out animation, or evidence that metadata independently verifies
pixels. There were **zero live TypeSafe calls, GPU runs or source generations**.
The next actual animation should collect these entries during source review so we
can evaluate practical value prospectively.

## Reuse

The saved `ending-review.json` is a complete example of the input format. Keep
contract selection separate from model recommendations; record source-frame indices
and evidence scope before supplying any semantic verdict.

```sh
.venv/bin/python -m animagic.source_coverage \
  --input experiments/out/typesafe_source_coverage/20260917T105450345051Z/ending-review.json \
  --output /tmp/animagic-ending-coverage.json \
  --root "$PWD"
```

The CLI refuses to overwrite an existing result. All artifact paths are relative to
the supplied review root. Preserve the resulting report beside the candidate's review
without treating it as an accepted source review.
