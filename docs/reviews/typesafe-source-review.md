# TypeSafe action contracts and source-review consistency

The first live development test shows useful language handling, but does **not**
qualify TypeSafe as an automatic source gate. It inferred a successful ending hold
from a real bow review that did not explicitly establish that hold. Existing source
review, numerical gates, persistent rejection and GPU dispatch remain authoritative.

## Hypothesis and scope

Before motion recovery, TypeSafe might help select action-specific checks and judge
whether written source observations support a particular requirement. This addresses
errors such as treating a bow's chest lean as bad posture, grounding a jump's flight,
or assuming a one-shot needs a seamless loop.

Implementation: `experiments/typesafe_source_review.py` and
`experiments/fixtures/typesafe_source_review.json`. The code owns fixed checklists
for bow, jump, gait, fall and prop interaction, with separate loop, held-ending and
terminal-pose requirements. Unsupported or compound actions and missing ending
intent have explicit unknown options. These are a limited experimental catalog,
not complete anatomy-specific qualification profiles or replacement numeric gates.

Three independent Choice questions share one request:

1. Select the action contract from intent.
2. Select playback intent from intent.
3. Compare observations with an explicitly supplied, narrow requirement, returning
   supported, contradicted, unknown or conflicting.

The third question uses a caller-specified requirement; it cannot see the other
answers. This isolates evidence interpretation from routing errors. It is **not**
a test of an end-to-end dynamically selected source gate. Code lists suggested
checks and the remaining unchecked requirements. Every output stays `needs_review`,
with GPU dispatch and asset acceptance false, including high-confidence support.

TypeSafe reads text observations and limitations only. It does not inspect frames,
validate their truth, recover motion or modify the mesh. No new video or GPU run
was needed for this test.

## Frozen experiment

Run: `experiments/out/typesafe_source_review/20260917T012629480492Z/`.
`protocol.json` saved all inputs, labels, requests, rule outputs, code hash and
fixture hash before the first live call. Individual files preserve raw responses,
probabilities, usage, request hashes and timings. No prompts, labels or rules were
changed after inspecting these results; there was one live run and no retries.

There are 28 development cases: four historical judgments reusing **two** bow
source reviews, plus 24 constructed scenarios. The historical observation excerpts
are checked against hash-bound local source reviews; saved decisions and conclusion
fields are withheld. Intent is an agent-authored restatement. The expected labels
and simple regex baseline were authored by the same agent, not independently.
Constructed cases cover intended lean, jump flight, seam evidence, prop contact,
contradictory reviewers, occlusion, sparse sampling, negation, missing evidence,
future instructions mistaken for observations, and an embedded instruction.

## Results

| Judgment | TypeSafe | Lexical rules |
| --- | ---: | ---: |
| Action contract | 25/28 | 25/28 |
| Playback intent | 28/28 | 27/28 |
| Evidence consistency | 26/28 | 23/28 |
| False “supported” judgments | **1** | **0** |

On the four historical judgments, TypeSafe matched **2/4** evidence labels versus
**4/4** for rules. On constructed scenarios it matched **24/24** versus **19/24**.
Do not collapse these into a claim of improved production safety: all TypeSafe
consistency errors occurred on the real saved review text, and the cases are not
independent held-out animations.

The lexical baseline is deliberately small and imperfect: for example it misses
“trotting” while matching “trot”, and some fingertip paraphrases. The comparison
shows potential beyond these specific rules, not superiority over a mature parser,
a stronger language model or the existing agent review process.

All 28 API requests completed and passed response validation. Median request time
was **0.157 seconds**; usage was **27,690 input / 4,282 output tokens**. These are
request timings and usage, not end-to-end review time or measured monetary savings.
The returned `jev-latest` alias is not an immutable model revision identifier.

## Failures retained

- **Unreviewed hold, h04:** the revised bow observations establish a return by four
  seconds, but do not explicitly say the final interval stayed still. Expected
  unknown; TypeSafe chose supported (probability 0.75, confidence 0.66). A successful
  return is not evidence of a stable hold. This is a false-support judgment, though
  the wrapper never accepts an asset from it.
- **Rejected source, h01:** explicit hind-foot rise was labeled conflicting instead
  of contradicted (0.53 vs 0.46 probability). This still calls for review, but the
  supplied observations contain no affirming planted-foot report for that interval.
- **Prop interaction, c11–c13:** “press, withdraw, hold” was routed to unknown in all
  three scenarios, despite correct contact judgments. The compound-action wording
  in the routing rubric may be too broad; that is a hypothesis, not an established
  explanation. Confidence was 0.70–0.77, so confidence alone did not identify the error.

The original bow's recorded rejection is untouched. The revised bow remains a
limited diagnostic source and its resulting skeletal fit remains failed; this test
cannot promote either result.

## Workflow use and next bounded test

Keep this as an optional advisory step **after a reviewer writes source observations
and before deciding whether to spend on recovery**, with contract planning possible
before source generation. A reviewer still establishes what is visible, what phase
was checked, and what remains unknown. Record accepted requirements explicitly;
do not use TypeSafe's predicted success to fill missing coverage.

The next useful trial would use new, prospectively collected per-requirement review
entries with explicit phase/visibility coverage. Code can require that coverage
before a “supported” suggestion is even eligible for review. Test whether TypeSafe
adds value within covered evidence, without using coverage metadata to pretend it
has independently verified pixels. Clarify primary actions versus their natural
subphases in a separate frozen routing comparison. Neither change is promoted by
this run, and no confidence threshold was selected after seeing the failures.

## Reproduce and validation

```sh
.venv/bin/python -m experiments.typesafe_source_review         # prepare only
.venv/bin/python -m experiments.typesafe_source_review --live  # new paid API evaluation
.venv/bin/python -m pytest -q tests/test_typesafe_source_review.py tests/test_typesafe_diagnostic_pilot.py tests/test_typesafe_retrieval_pilot.py
```

36 tests passed across the three TypeSafe pilots. They cover stale/tampered evidence,
label/path exclusion, malformed responses, exact checklist selection, unknown routes,
no acceptance/dispatch from support, failure persistence without retry or secret
logging, and separate historical/constructed result counts. Tests do not establish
judgment accuracy; the live results above measure that on this development set.

Design followed the installed TypeSafe skill and current
[HTTP API](https://docs.typesafe.ai/api.md),
[Choice guidance](https://docs.typesafe.ai/primitives/choice.md) and
[citation-check cookbook](https://docs.typesafe.ai/cookbooks/citation_check.md).
Live documents were retrieved with curl after the browsing tool rejected the URLs.
No cookbook confidence threshold was adopted.
