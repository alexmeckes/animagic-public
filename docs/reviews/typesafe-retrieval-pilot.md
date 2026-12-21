# TypeSafe prior-experiment retrieval test

2026-09-16. Read-only advisory evaluation using the installed TypeSafe skill,
[current API](https://docs.typesafe.ai/api.md) and
[retrieval cookbook](https://docs.typesafe.ai/cookbooks/rerank_typesafe.md).
This tests selection of one useful past experiment, not motion repair.

## Frozen design

Sixteen evidence cards use exact saved paragraphs from dog, raccoon and Salvage
reviews. Cards retain past interventions/results because those are the knowledge
to retrieve. Twenty positive constructed complaint scenarios span ten mechanism
families, two paraphrases each. Four additional scenarios have no applicable
record (cloth simulation, speech, fluids, material shading). These are hypothetical
analogs with provisional agent-authored labels, not newly observed failures.
Labels allow lists of acceptable records; each currently names one specific
mechanism precedent. Alternative relevance judgments remain possible.

BM25 (k1=1.5, b=.75) and sublinear TF-IDF/cosine use identical excerpts and a
fixed simple tokenizer. Each nominates its top six; their union becomes TypeSafe's
shortlist. TypeSafe uses one Choice over anonymized, deterministically shuffled
cards plus `none`. This is best-record selection, not independent relevance scores:
choice probabilities must not be reported as comparable per-record relevance.
The question asks for a useful inspection precedent, not proof of a root cause.
Report names, paths, gold labels and current-case outcomes are not sent.

Every request, expected label, candidate mapping, source-report hash and baseline
ranking is saved before the first inference in a timestamped `protocol.json`.
No prompt tuning, threshold tuning, retries or automatic pipeline actions.
Source freshness is checked before/after each request. Successful raw responses,
model identity, latency and usage are retained. Keys remain server-side in `.env`.

## First result

Run: `experiments/out/typesafe_retrieval/20260917T000717703834Z/`.
24/24 service requests completed, using `jev-latest`.

| Test | BM25 | TF-IDF | TypeSafe shortlist selection |
| --- | ---: | ---: | ---: |
| Expected top-one reference, positive scenarios | 10/20 | 9/20 | 16/20 |
| Correct no-match decision | 0/4 | 0/4 | 4/4 |

Lexical baselines abstain only at zero score. Their no-match comparison is weak
without a separately calibrated rejection policy; do not combine those rows into
one headline accuracy figure. Median TypeSafe request latency was .156 seconds;
usage was 46,763 input and 2,136 output tokens. No dollar-cost or GPU-savings claim.

TypeSafe recovered six positive cases that BM25 ranked incorrectly, with no
regressions against BM25. These include unrelated-limb influence described as a
hand twitch, neutral-pose calibration failing on bends, small rotation corrections
causing large distal displacements, and interpolation instead of changing keys.

All four positive misses (q04, q06, q07, q20) lacked their expected record in the
shortlist. TypeSafe selected a related but different mechanism rather than the
predeclared precedent. Correct selection on the sixteen covered positives was
16/16, but this small curated subset is not a general accuracy guarantee.

## One candidate-coverage ablation

Declared after examining the first result, before the follow-up inference: expose
all sixteen cards to every query. Preserve exact queries, labels, excerpts,
question wording, model alias, lexical baselines and validation. This isolates
candidate availability broadly; adding cards also changes context/order, so it
is not a perfectly isolated causal test of retrieval recall. Re-evaluate all
24 queries, not only failures, to detect regressions. Preserve the first run.
Do not tune prompts or labels based on this follow-up.

## Scope and reproduction

This is a frozen retrospective semantic-matching experiment, with curation and
label bias. Two paraphrases in each family are correlated. There is no held-out
character/action test, prospective animation investigation, independent reviewer,
embedding-search baseline or blind main-agent comparison. The agent creating
fixtures already knows the sources and cannot be an independent baseline.
A useful precedent does not establish that its repair is right for a new asset.

```sh
.venv/bin/python -m pytest tests/test_typesafe_retrieval_pilot.py tests/test_typesafe_diagnostic_pilot.py -q
.venv/bin/python -m experiments.typesafe_retrieval_pilot
.venv/bin/python -m experiments.typesafe_retrieval_pilot --live
.venv/bin/python -m experiments.typesafe_retrieval_pilot --live --all-records
```

Implementation: `experiments/typesafe_retrieval_pilot.py`; frozen cards/queries:
`experiments/fixtures/typesafe_retrieval.json`. Each invocation creates a new output
folder. Live requests require the existing `TYPESAFE_API_KEY`. Scripts stop at the
first service, schema or freshness failure. No new dependency, GPU inference,
asset edit or acceptance change is introduced.

## Full-catalog result and decision

Follow-up: `experiments/out/typesafe_retrieval/20260917T000846842992Z/`.
24/24 requests completed. TypeSafe selected the expected reference in **20/20**
positive scenarios and returned `none` for **4/4** no-match scenarios. The lexical
baselines remain 10/20 and 9/20 on positives. All ten two-paraphrase families have
both expected selections in this follow-up; the shortlist run had both in six.
No first-run correct answer regressed. This is still the same constructed set,
not a new validation set, and the follow-up was motivated by its observed misses.

`ablation-audit.json` verifies identical fixture hash, queries, labels, shared
excerpts, baseline rankings, model alias and instruction across the two runs.
Candidate availability/context changed. All four missing expected references were
recovered when available. There were no query/prompt changes or API retries.
Median full-catalog request latency was .175 seconds, with 100,431 input and
4,476 output tokens. It used about twice the input tokens of the shortlist run.
The API reported model alias `jev-latest`; no immutable backend model revision is
established by that alias alone.

This supports TypeSafe as an **advisory past-experiment selector** on this small
catalog. It does not overturn the earlier diagnostic-selector result (5/7 versus
rules at 6/7). Narrow memory retrieval is a different task from diagnosing the
current animation. Current evidence does not support delegating repair choice or
acceptance to it.

Practical next validation: before investigating a genuinely new animation problem,
freeze the complaint and available observations, retrieve prior records, and save
whether each is useful. Compare with the eventual investigation without exposing
its outcome to retrieval. Include near-matching but incompatible anatomy/action
records and stronger embedding retrieval. Do not promote this curated 16-card
catalog as coverage of the entire repository; at larger scale, improve candidate
recall and measure context/token cost. Keep source-linked excerpts available for
the main agent/user to inspect, and let deterministic gates remain authoritative.
