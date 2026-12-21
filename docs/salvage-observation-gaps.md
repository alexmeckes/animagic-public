# Salvage generated-run observation-gap test

The work is focused on the Salvage deckhand character. Fox benchmarks remain
background evidence; they are not the current animation deliverable.

The same-take periodic prior was tested on the character's actual saved
generated run. Its input is the full 192-frame balance-refit motion with the
existing static repaired skin held fixed. No motion from the manually authored
run, new geometry, new model, video request or tracking request was used.

After the first second, the right leg has 26 frames with fewer than three
accepted subtree observations. The left thigh supplies a measured cadence of
1.094 seconds, and visible right-leg rotations fit that cadence with explained
variance 0.938. The candidate fills only those gaps. All other frames and
unaffected vertices remain exactly unchanged. The never-observed right arm is
unchanged; this prior cannot infer it.

**Decision: rejected.** On actual exported/reimported GLBs:

| Measurement | Input | Gap candidate |
| --- | ---: | ---: |
| Peak acceleration (% rest diagonal / s²) | 2781.47 | 3687.34 |
| Ground penetration (% rest diagonal) | 2.932 | 2.932 |
| Left paw-region peak strain (%) | 50.57 | 50.57 |
| Right paw-region peak strain (%) | 41.51 | 41.51 |
| Trusted target reprojection median (px, pre-export) | 12.076 | 12.084 |

Export roundtrip passes for both. The candidate does not improve worst
deformation or floor contact and increases abrupt motion. Short local patches
are therefore not accepted as an automatic repair for this character. The
retained repaired run is untouched; this is a rejected diagnostic candidate.

Evidence: `experiments/out/salvage_run_pilot/observation_gaps/`, containing input
and candidate GLBs, motion arrays, exact changed frames, input hashes, separate
actual-export reports, and front/source-side/opposite-side previews. The full
eight-second take is not a closed-loop delivery. There is no ground truth for
this generated source, so reprojection is not a motion-correctness certificate.

The [complete-stride comparison](salvage-whole-stride.md) is now available as
a review candidate. It improves deformation/sole tilt but becomes stiffer and
does not qualify as a replacement. That character-focused repair optimizes the complete stride with
observation confidence, temporal continuity, anatomical knee control and foot
contacts together. Rig/skin must stay fixed during that motion comparison.
Never-observed-arm inference needs an explicit prior and separate disclosure.

Reproduction: `.venv/bin/python -m experiments.refit_salvage_observation_gaps`.
