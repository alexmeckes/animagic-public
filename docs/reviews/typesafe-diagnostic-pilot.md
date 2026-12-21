# TypeSafe diagnostic pilot

2026-09-16. Built the read-only evaluation using the installed TypeSafe skill and
current [HTTP API](https://docs.typesafe.ai/api.md),
[Choice](https://docs.typesafe.ai/primitives/choice.md) and
[function-calling cookbook](https://docs.typesafe.ai/cookbooks/function_calling.md).
**Live development test completed: 7/7 requests succeeded.**
No GPU run, animation edit or acceptance change.

## Bounded hypothesis

A semantic selector may identify the appropriate next diagnostic from mixed
review observations better than a small numerical rule baseline. In particular,
a visually documented mismatch between source paws and recovered reference paws
should prompt a source/reference inspection even without a calibrated 3D angle.
This tests selection of an inspection, not the ability to fix animation.

`experiments/typesafe_diagnostic_pilot.py` asks two independent Choice questions
in each request: next diagnostic and whether upstream mismatch is supported.
The latter can be unknown. Diagnostic choices include source/recovery,
registration, joint fitting, skin deformation, export, and missing evidence.
Several layers can fail together; the next inspection answers the stated focus,
not a claim that a single root cause explains the animation.

## Cases and local results

| Case | Evidence | Provisional next inspection | Numeric rule |
| --- | --- | --- | --- |
| 01 | Trot front paw responds to unrelated hind-leg rotation | Skin | Match |
| 02 | Frozen-motion weight repair improves shape but loses paw path | Joint fit | Match |
| 03 | Source crouch paws flat; dense reference already curled | Source/recovery | Abstains |
| 04 | Orientation correction improves tracking but pinches paw shape | Skin | Match |
| 05 | Rigid paw core shifts distortion into wrist transition | Skin | Match |
| 06 | Complaint with observations/measurements withheld | Gather evidence | Match |
| 07 | Synthetic conflicting descriptions of the same frame | Gather evidence | Match |

Rules match **6/7 provisional labels**. These labels and rules were authored
alongside the fixtures by Codex. Five cases reuse the same dog's trot/jump trials;
two are explicitly synthetic evidence ablations. This is development coverage,
not an independent benchmark or held-out generalization result. Case 03 is the
main semantic opportunity; no claim of TypeSafe superiority before live results.
Registration/export routes and upstream agreement currently lack positive cases.
There is no independent existing-agent comparison.

The local tests exercise stale evidence, label leakage, invalid/unknown outputs,
service failure, dry-run reporting and mocked successful-response storage. Mocked
responses are test fixtures only and never appear as measured TypeSafe outcomes.

## Reproduce

From the repository root:

```sh
.venv/bin/python -m pytest tests/test_typesafe_diagnostic_pilot.py -q
.venv/bin/python -m experiments.typesafe_diagnostic_pilot
```

Add `TYPESAFE_API_KEY` to the existing local `.env`, then run once:

```sh
.venv/bin/python -m experiments.typesafe_diagnostic_pilot --live
```

The live run submits up to seven requests, each with two questions, using
`jev-latest`. It stops at the first service/schema/freshness error without blind
retries. It uses existing `httpx`; no extra SDK dependency. Timestamped output
folders under `experiments/out/typesafe_diagnostics/` preserve exact curated
requests, question version, request hash, raw successful responses, returned
model identity, token usage when returned, latency, and local comparisons.
An incomplete run is scored only against the same live subset of rules.

Gold labels, report titles, report paths and conclusions are excluded from model
state. State contains manually curated observations and measurements plus source
report hashes. These hashes validate the saved reports, **not current animation
artifact freshness**; this is historical evaluation, not a production adapter.
Source reports are checked before and after inference. Synthetic observations
are explicitly marked. No full reports, images, meshes or credentials are sent
as state. No claim of visual inspection by TypeSafe.

There is no confidence threshold, repair dispatch, GPU dispatch, asset promotion
or acceptance writer in this harness. Numeric gates and persistent user rejection
remain authoritative in the existing workflow. Actual confidence distributions
and disagreement cases must be inspected before deciding whether to expand the
pilot. Dollar cost, GPU savings and false acceptance have not been measured.

## First live result

Saved run: `experiments/out/typesafe_diagnostics/20260916T235959041787Z/`.
All seven requests completed with the original v1 questions, without retries or
prompt tuning. TypeSafe matched 5/7 provisional next-diagnostic labels, versus
6/7 for the rule baseline on the same cases. Its independent upstream judgment
matched 6/7 labels. Both missing/conflicting-evidence cases selected gathering
more evidence.

The two diagnostic disagreements:

- Case 02 selected registration (confidence .21) instead of joint fitting after
  the frozen-motion skin change. The supplied evidence contains no registration
  change. This selection does not add value over the numerical rule.
- Case 03 selected gathering evidence (confidence .60) and upstream unknown,
  instead of source/recovery inspection and mismatch supported. The prompt includes
  different camera views and lacks calibrated 3D orientation, so this may be a
  defensible conservative response rather than an unambiguous model error. The
  fixture mixes visual evidence sufficient to inspect a stage with a stronger
  question about establishing mismatch; retain this ambiguity when interpreting
  the predeclared score. Do not relabel after seeing results to claim improvement.

This first test does not establish improvement over rules. Keep TypeSafe advisory.
Before another experiment, clarify the evidence standard for selecting inspection
versus establishing a defect, and add independent cases rather than tuning until
these seven labels pass. No confidence threshold is justified by this sample.
