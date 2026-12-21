# Missing-limb reconstruction trial

The same-take periodic prior improved a deliberately hidden fox hind leg in
walk and run. It did not solve a completely unseen limb and declined the biped
case. This is an experimental recovery result, not a promoted production repair.

## Frozen comparison

Three saved four-second, 24 FPS reference clips were used: fox Walk, fox Run,
and the pear biped walk reference. Each uses the same prepared rig and saved
camera/tracks throughout. The positive-X member of the first inferred hind-leg
pair supplies the target, selected from rest geometry before inspecting scores:
`b_LeftLeg01_015` on fox and `L_Thigh` on pear.

Nine unchanged single-pass 300-iteration IK solves cover three conditions per
clip: original observations; target withheld on frames 32–63 (1.333–2.667 s);
and target withheld for the full clip. All queried vertices with more than
1e-6 total target-subtree skin influence are withheld, including blended
interface vertices. Their coordinates are replaced by zeros and explicitly
hard-masked. The original soft-visibility policy is preserved elsewhere.
Historical colour/deduplication rejection masks are used only to inventory
trusted training evidence, not silently enabled as a new solver policy.

The candidate receives only the masked solve, observation counts, the target
and donor bone lists, and frame rate. It estimates cadence from other observed
limb rotations, then fits two harmonics to the target's own visible motion.
It excludes three frames around the gap from training and eases changes inside
the gap on SO(3). It never receives ground truth or the original-observation
solve. No half-cycle mirror assumption is made. Insufficient target observations,
cadence, phase coverage, or rotation bounds cause abstention.

Ground truth is loaded after all candidates for each case exist. Rest-position
and skin-weight correspondence aligns source and prepared vertices. Source
files, effective candidate track caches, prior implementation hash and protocol
are retained under `experiments/out/missing_limb/<case>/`.

## Matched hidden-interval results

Mean target-region vertex error, percent of world-space rest-mesh diagonal:

| Reference | Original observations | Hidden / baseline | Hidden / prior | Error reduction |
| --- | ---: | ---: | ---: | ---: |
| Fox walk | 1.910 | 4.876 | 1.978 | 59.4% |
| Fox run | 5.674 | 8.155 | 5.246 | 35.7% |
| Biped | 1.635 | 5.025 | 5.025 | Abstained |

Mean target-bone angular error over that same interval changes from 18.19 to
7.60 degrees for walk and 37.59 to 17.96 degrees for run. Unaffected vertices
and all frames outside the withheld interval are exactly unchanged in the
saved candidate bakes. The biped has no other inferred leg meeting the fixed
75% observation-coverage requirement for a cadence donor. Its reference also
settles late in the take; this is not an established steady-loop benchmark.
All three completely hidden conditions correctly abstain for insufficient
target observations. This prior therefore cannot repair Salvage's never-seen
right arm by itself.

## Quality boundary

The fox candidates preserve the existing full-clip peak floor, acceleration,
and per-paw strain values, plus attachment continuity. Those maxima are not a
claim that every frame/contact improves. Inferred target support disappears
after completion; it is also absent on that target in the known reference.
Consequently a lower inferred slip value cannot be claimed as improved planted
foot contact. The reference clips themselves fail the current strict floor and
other quality checks. Ground-truth recovery and game-ready physical acceptance
are different measurements and remain separate.

The unchanged solver was isolated at its first pass. The shared second pass,
root-motion recovery and foot-lock cleanup have not yet been tested with this
prior. There were no new model/video/tracking requests, provider calls, mesh or
skin edits. No generated-case repairs or production defaults were changed.

Four actual fox GLBs (masked baseline and prior for both actions) were exported
and reimported. Mesh correspondence, animation presence and export roundtrip
pass; maximum roundtrip error is below 0.000045% of mesh diagonal. All remain
`needs_review`. The four-second benchmark windows are not closed-loop deliveries.
Textured previews and opposite-view samples accompany the measurements.

## Files and reproduction

- `experiments/periodic_limb_prior.py`: experimental motion completion.
- `experiments/exp_missing_limb.py`: input isolation, solves, truth evaluation.
- `experiments/summarize_missing_limb.py`: matched-window scores and foot plots.
- `experiments/out/missing_limb/summary.json`: combined results.
- `experiments/out/missing_limb/comparison.mp4`: actual export previews; yellow
  marker identifies the withheld interval.
- `experiments/out/missing_limb/foot_trajectories.png`: reference versus baseline
  and prior, including the unchanged biped result.
- `experiments/out/missing_limb/opposite_contact_sheet.png`: reverse-side review.

```sh
.venv/bin/python -m experiments.exp_missing_limb walk run biped --out experiments/out/missing_limb_repeat
.venv/bin/python -m experiments.summarize_missing_limb
.venv/bin/pytest -q
```

The summarizer reads the retained default trial. Existing completed case results
are never silently reused or overwritten by a new solve. Validation: 102 tests
pass, including synthetic periodic recovery, exact untouched-region preservation,
nonperiodic refusal, entirely missing motion and axis-angle branch refusal.

The next bounded test is this prior inside the shared two-pass/contact workflow
on the same frozen inputs. Keep the observed limb's phase intact and constrain
contact geometry during completion. A fully unseen limb requires another source
of information, such as a validated action-specific prior or synchronized view;
repetition from that limb's own observations cannot supply it.
