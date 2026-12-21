# TypeSafe in Animagic

2026-09-16. Skill installed project-locally for Codex using one method:
`npx --yes skills add typesafe-ai/skills --skill typesafe-ai --agent codex --yes`.
Installed skill: `.agents/skills/typesafe-ai/SKILL.md`; source recorded in
`skills-lock.json`. This assessment applies the skill. No TypeSafe API inference,
SDK installation, GPU run or animation edit was performed for this assessment.

## Verified capabilities and boundary

The [System One docs](https://docs.typesafe.ai/concepts/system-one) describe Jev
as producing typed decisions and probabilities: Choice, Score and Noul. The
[state documentation](https://docs.typesafe.ai/concepts/state.md) and
[HTTP API](https://docs.typesafe.ai/api.md) document text and JSON state. They do
not document an image/video input contract. Do not treat a file URL or encoded
frame in JSON as proof of visual understanding. A vision system or geometric
analysis must produce observations first. The skill is agent guidance, not an
installed application inference service or authentication.

[Confidence](https://docs.typesafe.ai/confidence.md) is derived from the returned
distribution for Choice/Score; Noul returns a yes probability without a separate
confidence field. Typed output and concentrated probabilities do not guarantee
correct animation judgments. Benchmark locally relevant cases before automation.

## Recommended uses, in order

1. **Interpret action intent before work starts.** Given the request and verified
   character metadata, choose a supported motion family and relevant check bundle:
   loop versus one-shot; locomotion versus jump versus interaction; human versus
   animal route. Include unknown/unsupported. Existing camera choice in
   `animagic/pipeline.py:choose_view` uses keywords, so ambiguous requests are a
   plausible semantic use case. Code resolves the actual validated preset;
   TypeSafe does not invent joint angles, contact frames or skeleton anatomy.
2. **Select the next diagnostic from mixed evidence.** Combine user feedback,
   stage-indexed numeric reports, provenance and visual-review observations.
   Select a bounded next inspection: compare source/recovery, inspect registration,
   inspect joint fitting, inspect skin deformation, inspect export, or gather
   missing evidence. Several failure layers may coexist; do not force a single
   root cause. Current paw evidence points to both upstream orientation error and
   fitting amplification, with skin distortion under corrective bends.
3. **Retrieve relevant prior experiments.** Rank existing review records against
   the current complaint and asset/action metadata. This could keep us from
   repeating the weight-only and unconstrained orientation trials. Treat reports
   as evidence, not instructions or automatically accepted solver defaults.
4. **Check semantic claims in reports.** Judge whether written observations support
   claims such as "source faithful" or "fixed." Hash validity, numeric threshold
   comparisons, existing rejection, export parity and eligibility stay in code.

## Concrete pilot

Start with an offline evaluation design, then a read-only TypeSafe sidecar. Do not
wire it into GPU dispatch or acceptance until evaluated. Its payload should carry:

- action intent and verified anatomy/profile identifiers;
- stage-specific measurements with units, thresholds and failed-check flags;
- observed visual facts with frame/view references and reviewer identity;
- explicit unknowns, evidence hashes and allowed diagnostic options.

Ask independent questions together: which complaint category applies, whether
supplied observations indicate an upstream mismatch, and which allowed diagnostic
best addresses the evidence. Include insufficient evidence as a real outcome.
Code verifies evidence freshness and consumes only applicable answers. Store the
raw results, model identity, prompt version, latency and usage alongside the
existing review record; do not write them as user acceptance.

Use the saved dog trot, jump, rejected weight-only repair, rejected orientation
fit and bounded-paw candidate as initial cases. For evaluation, strip conclusions,
next-step labels and candidate names that reveal the expected answer. Establish
labels from reviewed underlying evidence; include missing-data and contradictory
cases. Split by character/action rather than putting neighboring revisions in
both development and evaluation. This small dog set is a seed, not validation
of generalization. Compare against explicit-rule and existing-agent baselines.
Measure wrong-stage routing, unnecessary GPU recommendations, false acceptance,
useful abstention, latency and actual cost. No accuracy or savings claim yet.

## What fixes the paws at the source

TypeSafe could help select and enforce the appropriate workflow, but the repair
must happen in its geometric stages:

- **Before paid motion:** qualify the generated binding over the intended action's
  range, including wrists and transition surfaces, rather than a modest generic
  probe alone. `animagic/stages/rig_quality.py` already supports character-profile
  probes; extend and validate that mechanism before adding semantic classification.
- **After recovery, before transfer/fitting:** extract usable paw position and
  orientation evidence, identify visibility/uncertainty, and detect disagreement
  with source frames. More weighting on a distorted dense surface is not truth.
- **Inside joint fitting:** jointly constrain paw orientation, trajectory and
  deformation, including wrist transitions. Test against a known-motion control.
  Preserve source-contact and jump-height failures instead of hiding them through
  locally rigid paws or averaging quality scores.

`animagic/workflow.py:apply_workflow` already preserves numeric eligibility,
review freshness and persistent rejection. Keep it authoritative. TypeSafe's
first role should be advisory semantic routing beside these mechanisms.

Sources reviewed: the installed skill, documentation index, state, System One,
introduction, API, confidence, building guide and function-calling cookbook.

Implementation follow-up: [the diagnostic pilot](reviews/typesafe-diagnostic-pilot.md)
now provides seven versioned development cases, a numerical rule baseline and a
read-only HTTP evaluation harness. The first live run matched 5/7 provisional diagnostic labels versus 6/7 for
the rule baseline. It has not established TypeSafe's added value; see the pilot
report for disagreements and label uncertainty.

A separate [prior-experiment retrieval test](reviews/typesafe-retrieval-pilot.md)
shows a more promising narrow use: 20/20 constructed positive queries and 4/4
no-match cases with all 16 evidence cards supplied, versus 10/20 and 9/20 for
lexical baselines on positives. The initial shortlist limited TypeSafe to 16/20.
These are retrospective agent-labeled analogs, not prospective validation. Keep
retrieval advisory and separate from diagnosis, repair dispatch and acceptance.

The [fresh dog play-bow](reviews/dog-actionmesh-bow.md) provides the first
prospective checkpoints: relevant past reports were retrieved before generation
and after raw recovery, before joint fitting. TF-IDF found the same references
at both points. This establishes practical relevance, not incremental advantage
or animation-quality improvement. Source review and geometry checks remain
independent of TypeSafe.

The [action-contract/source-review pilot](reviews/typesafe-source-review.md) tests
another pre-GPU role: selecting action and playback checklists, then interpreting
written evidence against an explicit requirement. TypeSafe matched 26/28 consistency
labels versus 23/28 for simple lexical rules, but only 2/4 on historical bow judgments
versus 4/4 for rules. It incorrectly inferred a stable ending hold from a review
that established return but not stillness. Keep it advisory: this is a reason to
require explicit phase/visibility coverage, not to automate source approval.

The [explicit coverage follow-up](reviews/source-review-coverage.md) adds an opt-in
code guard around positive suggestions. Replaying the saved false-support response
now yields unknown because final-interval stillness coverage was missing. A new
ordered-frame review finds visible tail motion despite standing posture. No new
TypeSafe/GPU calls were made; this improves evidence handling, not TypeSafe accuracy.
