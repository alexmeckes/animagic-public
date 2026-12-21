# Salvage fall: additional-view trial

Active trial, 2026-09-11. Same saved five-second natural/goofy fall and conditioned
SkinTokens deckhand. One SV4D 2.0 job generates four additional views; no new source,
rigging, R-DMesh prediction or change to the rejected baselines.

Hypothesis: generated views retain the fall's timing and identity and provide
credible hidden-limb observations. First review the views; only use consistent
views with credible rig correspondence in reconstruction. Additional plausible
images do not establish additional measured 3D evidence.

Runner: `experiments/salvage_fall_multiview.py`. Output:
`experiments/out/salvage_fall_multiview/`. Protocol pins 41 source frames across the
whole clip, fixed crop/padding, requested angles, code/input hashes and run budget.
Four relative azimuths: 60°, 120°, 180°, 240°; relative elevation zero. Angles are
conditioning requests, not calibrated cameras. Seed 23, 50 steps, same model and
pinned upstream source as the earlier SV4D tests.

The four-view checkpoint uses 12-frame windows. The unmodified upstream schedule
starts its four windows at frames 0, 11, 22 and 29 for this 41-frame clip; inspect
the overlap boundaries. (The initial draft's repeated-window description was
incorrect; this documentation correction changes no inference settings.) Returned
10 fps previews must be retimed to the source sample schedule for comparison.
Model output timing does not prove event synchronization.

Existing pod only; 30-minute complete GPU-section budget; stop before local review.
Isolated SV4D environment may need restoration after a container restart. Other
model environments and production defaults remain unchanged.

Previous evidence: [fox benchmark](../sv4d-fox-benchmark.md) improved overall error
but failed to provide credible hidden hind-leg matches. For this character, inspect
hands/boots and their identities explicitly rather than relying on total matches.

Result: **four additional views generated successfully**. Broad fall phases are
qualitatively coherent; precise reconstruction remains blocked by correspondence.
No completed 3D animation, deformation, engine or user acceptance is implied.

## Results and scope

All five saved videos have 41 frames at 576×576. Four-window sampling took
670.6 seconds; the complete GPU section, including isolated environment restoration,
model loading and transfer, took 941.95 seconds. The saved SV4D checkpoint was
reused; the restored environment also downloaded an auxiliary 890 MB encoder
asset. Pod `9863e71m70hkst` was verified `EXITED` before local review. No new
SkinTokens, R-DMesh, fal video generation or CoTracker inference ran.

Sampled action frames show the step around 1 second, hands reaching around 1.6
seconds, belly landing around 2.1–2.5 seconds, then a prone hold through the finish
in all four generated views. This is materially more promising as a motion
reference than the mostly upright raw R-DMesh prediction. It is not a quantitative
3D improvement claim: no fused skeleton was solved from these views.

The model changes surface colors, body proportions and facial appearance. In
particular it extends visible-side purple/blue arm colors to the opposite arm,
where the actual rig's marker colors differ. The hidden back/torso pattern is also
invented. Initial matching finds some points in each generated view, but **none on
the previously unobserved right upper arm, forearm or hand**. No right thigh,
calf, foot or toe survives either. The accepted points are mostly head and near-side
leg points; a low residual on those points does not qualify the missing limbs.

| View | Accepted initial queries | Median reprojection | Camera adjustment | Hidden-arm queries |
| --- | ---: | ---: | ---: | ---: |
| Source | 574 | 0.154 px | 0.051° | 0 |
| +60° | 48 | 2.306 px | 12.003° | 0 |
| +120° | 28 | 1.322 px | 4.789° | 0 |
| +180° | 27 | 1.763 px | 11.275° | 0 |
| +240° | 63 | 1.581 px | 10.867° | 0 |

These cameras are fits to a small set of inferred first-frame correspondences;
they are not validated across the clip. The opposite view's 27 points all lie on
the head. Do not interpret successful PnP as whole-body or hidden-limb coverage.

**Correction to the initial visual impression:** the source-side view makes the
arms appear lowered through foreshortening, but the actual neutral rig has them
extended. The same-rig turnaround comparison shows that extended arms in the novel
views are not, by themselves, an invented starting pose. The main demonstrated
failures are surface identity/correspondence and shape differences. Keep
`review/rest_vs_generated.jpg` with this conclusion.

No tracking/fusion was launched after this check: there are no accepted hidden-limb
queries to contribute, and broader camera/shape agreement remains unqualified.
The views are retained as candidate motion references. The next useful test is
anatomical limb/joint correspondence that tolerates generated texture changes,
with left/right identity and reprojection checks. Merely relaxing all color filters
would not establish correct surface identity. Do not regenerate the views first.

## Review artifacts

- `review/comparison.mp4`: source and four additional views, five seconds, no loop.
- `review/comparison_slow.mp4`: half-speed comparison.
- `review/action_sheet.jpg`, `landing_sheet.jpg`: sampled phase evidence.
- `review/rest_vs_generated.jpg`: actual rig reference versus inferred appearance.
- `correspondence/report.json`: initial matching reports and per-bone counts.
- `correspondence/identity_controls.json`: matcher controls on the actual renders.
- `review/artifacts.json`, `completion.json`: hash-bound decisions and service scope.

Comparison videos restore the original 120-frame/24-fps timeline using the saved
source indices and nearest-sample holds; no interpolated motion or extra generated
frames are claimed. Uniformly playing 41 frames at 8.2 fps differs from their exact
source timestamps by up to 0.0803 seconds, so the review uses the saved mapping
instead. Broad phase agreement is a sampled visual judgment, not proof of exact
synchronization, hidden-limb truth, contacts or engine playback.

## Correspondence control before generated-view review

Static renders of the frozen rig were made at the five proposed angles using the
same tracking-material function. They are initial-pose references only, never
known fall motion. Saved-camera transforms include fixed crop/padding/resize and
SV4D's extra framing. An initial source-view control against the exact processed
input accepts 574/1,000 queries, with 0.154 px median reprojection and 0.051° camera
adjustment. No `R_Upperarm`, `R_Forearm` or `R_Hand` query survives: the source-side
hidden-arm gap is present even though source correspondence works well.

Generated first-frame registration uses the earlier benchmark's fixed checks:
forward/backward flow disagreement <2 px, displacement <32 px, hue difference
<11/180, two-pixel deduplication, PnP threshold 4 px, final reprojection <6 px,
at least ten inliers, camera rotation adjustment at most 30°. Reports retain
all regional counts, including zeros. These checks do not establish correct
motion, calibrated later cameras or independent hidden-limb truth.

The model cannot observe colors assigned only to hidden limbs. Therefore a failed
color-based correspondence may reflect invented appearance rather than an
incorrect action. Review these failure classes separately. Do not relax matching
thresholds until a fit passes, or claim generated views are useless solely because
the current surface matcher cannot identify their inferred limb colors.
