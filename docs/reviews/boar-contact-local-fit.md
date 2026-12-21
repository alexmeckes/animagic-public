# Boar walk: bounded local hoof-support trial

**Decision: keep the existing boar animation.** The local joint fit reduces
penetration against the normalized rest-mesh floor but still leaves substantial
penetration and worsens agreement for both source-visible sole regions. The
candidate is a verified skeletal diagnostic, not a qualified contact repair.

## Frozen inputs and one bounded hypothesis

The existing [five-second 28-bone SkinTokens animation](../../experiments/out/boar_walk/boar-walk-rigged.glb),
[dense transfer](../../experiments/out/boar_walk/dense/candidate.npz),
[rig data](../../experiments/out/boar_walk/skintokens/rig-data.npz) and
[source video](../../experiments/out/boar_walk/source.mp4) remained unchanged.
The trial changed only local X-axis rotations in the four leg chains, with
per-joint corrections capped at 18 degrees and the body/root, rig weights and
bone lengths frozen. A soft penalty acted on the underside of each hoof during
reviewed low phases. It did **not** lock hooves in world space.

The source is a centered, in-place walk. Its image does not provide an
independently calibrated ground plane or belt speed. From the near-side low
phases, the trial estimates an approximate backward sole speed of 0.190 model
units/second; the individual intervals vary widely. Consequently, the orange
line in the [equal-scale comparison sheet](../../experiments/out/boar_walk/contact-fit-followup/review/floor-comparison.jpg)
and [whole-clip comparison video](../../experiments/out/boar_walk/contact-fit-followup/review/floor-side-by-side-labeled.mp4)
shows **inferred z=0 from the rest mesh**, not observed source-video ground.
The [annotation and complete metrics](../../experiments/out/boar_walk/contact-fit-followup/metrics.json)
record near-side candidate-support intervals at confidence 0.65–0.70 and
partly occluded far-side intervals at 0.30–0.35. These are reviewed hypotheses,
not independent contact labels.

## Results

| Measurement | Frozen baseline | First local fit | Targeted follow-up |
| --- | ---: | ---: | ---: |
| Worst mesh z below inferred floor | -0.0333 | -0.0242 | -0.0242 |
| Whole-surface p95 error / body height vs dense target | 0.02277 | 0.02321 | 0.02268 |
| Near-front sole p95 error / height | 0.01987 | 0.02413 | 0.02413 |
| Near-hind sole p95 error / height | 0.01536 | 0.02311 | 0.01796 |
| Rear-ankle edge-ratio p99 | 1.483 | 1.454 | 1.465 |

The first fit's near-hind regression is material. The dense target itself puts
that sole about 0.0276 below the inferred floor during its low phases, so the
source-fidelity and floor terms conflict. One targeted follow-up reduced only
the near-hind floor prior to 25% of its initial weight. It restored much of the
dense fit, but did not solve the underlying contact problem. The near-front
target fit also worsens about 21% in both trials. The follow-up still reaches
-0.0203 at the near hind and -0.0242 at the far front. Belt-relative spans
within the proposed near-side support intervals reach about 0.10–0.12 model
units; the intervals and belt estimate are too uncertain to interpret these as
calibrated slip measurements, but they do not support a planted-foot claim.

The full clip was visually reviewed from the source side in the labeled video,
with six opposite-side frames rendered in
[`review/`](../../experiments/out/boar_walk/contact-fit-followup/review/).
Leg differences are subtle at playback scale, and the floor rail exposes the
remaining underside crossings. The contact result is not visibly convincing
enough to outweigh the source-visible sole regressions. No user acceptance is
attributed to the diagnostic. The [hash-bound rejection receipt](../../experiments/out/boar_walk/contact-fit-followup/review.json)
keeps the original export selected.

## Export verification and next test

The follow-up [rigged GLB](../../experiments/out/boar_walk/boar-walk-contact-followup.glb)
is the original textured mesh with one skin, 28 animated bones and zero morphs.
Its [Blender reimport](../../experiments/out/boar_walk/contact-fit-followup/roundtrip.json)
and [Godot 4.7 headless imported-skin check](../../experiments/out/boar_walk/contact-fit-followup/godot_check/parity.json)
both pass 601 samples at 120 fps, with maximum vertex errors 7.89e-6 and
3.16e-5 respectively. These checks establish playback parity, not physical
contact or rendered Godot quality for this trial.

The next contact test needs ground and motion calibrated **before** skeletal
fitting: track visible hoof/floor evidence in the source with occlusion
confidence, choose whether the deliverable uses treadmill-style in-place
motion or a translating game root, and reconcile the ActionMesh/dense surface
height with that choice. Then fit local support on the same rig and compare
source-visible hoof error, both-side ankle shape, support clearance and actual
engine playback. The current source and dense target cannot both be preserved
exactly while imposing z=0 on every low hoof, so another post-fit floor-weight
sweep would not isolate the root cause.

Scripts: [initial test](../../experiments/test_boar_contact_fit.py),
[targeted follow-up](../../experiments/test_boar_contact_fit_followup.py),
[floor review renderer](../../experiments/render_boar_contact_comparison.py),
[Blender export check](../../experiments/check_boar_contact_blender.py).
