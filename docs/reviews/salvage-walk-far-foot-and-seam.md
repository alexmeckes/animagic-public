# Salvage walk: far-leg depth and coupled crotch binding

The combined candidate improves the far toe's source agreement and reduces crotch
stretch while retaining the previous grounding improvement. These were separate
controlled steps: far-leg motion first, then weights on frozen motion. No shared
solver defaults or production acceptance are inferred.

## Intent and provenance

Continue the same AI-video-to-animation Salvage walk. The starting candidate is
`experiments/out/salvage_walk_contact_fit/candidate.npz`, which improved contacts
but regressed far-foot image agreement and crotch strain. User asked to fix those
remaining issues. Reuse the original source video, conditioned SkinTokens rig,
pose-aware compressed binding and saved recovery. No new GPU model, fal video,
SkinTokens prediction or 17-pose inference memory ran.

Artifacts:

- `experiments/out/salvage_walk_far_foot/`: far-leg motion with original binding.
- `experiments/out/salvage_walk_crotch_bind/`: rejected heuristic weight patch.
- `experiments/out/salvage_walk_crotch_fit/`: final motion, fitted patch, static
  `rigged.glb`, `rig_data.npz`, comparison videos and validation.

Each trial has a frozen protocol and input hashes. Final `review-hashes.json`
records the exact outputs and this review. The baseline animation is preserved.
Playback remains five seconds, 64 frames at 12.8 FPS, in place; no loop or engine
animation qualification was added.

## Motion diagnosis and change

The far leg's inward abduction saturated near the previous nine-degree bound.
Intersecting source toe rays with the assumed toe-height plane suggests a narrower
stance: far X averages approximately zero, versus rest far-ankle X of −.107.
This is a camera/depth inference, not measured 3D truth. Source region centroids
are partial surface observations and can drift with occlusion or generated color.

A single 500-step CPU fit allows up to approximately 32° far-leg abduction, with
same-time source toe observations, the existing sole-height and heel/toe priors,
the previous inferred belt model, and a soft .10-unit lateral boot-center gap.
Only far thigh/calf/foot/toe motion changes. Root, pelvis, near-leg skeleton,
upper-body pose and cameras are fixed. This separation prior is not a full
triangle collision constraint.

| Far-foot diagnostic | Previous contact fit | Far-leg correction |
| --- | ---: | ---: |
| Excluded-frame toe error mean | 35.08px | 16.87px |
| Excluded-frame toe error maximum | 48.95px | 29.80px |
| Worst floor height | −.000138 | −.000147 |
| Maximum absolute assumed-stance floor gap | .000921 | .002108 |
| Mean assumed-stance sole tilt | 2.77° | 6.28° |
| Mean residual against inferred belt | .02991 | .05021 |

The far-foot match improves while contact orientation and belt agreement regress
modestly. Neither contact metric is ground truth: support windows, floor and belt
are inherited assumptions. The full-boot four-subdivision audit retains 253
samples per side; worst far penetration is .000273, with none below −.005.
Upper-body rotations/positions and near-leg skeleton are exactly unchanged.
Small near-mesh changes from existing cross-leg weights remain below the scale
of the reported source/contact metrics. No foot yaw or roll recovery was added.

## Binding diagnosis and rejected trial

At the prior peak seam, vertex 510 blends Hip/L_Thigh/R_Thigh/R_Calf; adjacent
vertex 512 blends L_Thigh/L_Calf/R_Thigh/R_Calf. The different calf contributions
pull neighboring crotch vertices apart during knee motion.

A deterministic 166-vertex patch first reassigned calf influence to parent thighs,
smoothed neighbors and tapered boundaries. Its worst walking stretch decreased
3.865→3.272×, but regional p99 worsened 1.786→2.076×, compression worsened, and
several probe cases regressed. It is rejected and preserved. An initial code
attempt aborted before creating weights because diffusion introduced tiny
out-of-region bone supports; the corrected support projection is documented in
that trial. No quality result was discarded.

## Coupled weight fit

The replacement fits neighboring posed edge vectors together and penalizes surface
movement from the original bind. Each vertex has four fixed candidate influences:
Hip, L_Thigh, R_Thigh and its strongest remaining original influence. Seven rows
initially lacked Hip; losing their weaker calf transfers that mass to its parent
thigh. Positive normalized weights are optimized; coincident vertices share
parameters. The target edge direction follows the polar rotation of the original
mean weighted rotation and retains rest length. This is an inferred local rigidity
prior, not observed correct skin geometry.

The region is fixed at absX<.075, Z=.17..37. All incident edges, including region
boundaries, are measured. 166 vertices change; 9,543 vertices remain exactly
unchanged under the same motion. There are at most four influences per vertex.
The near/far boot regions are outside the patch, so their contact and source
metrics remain exactly those of the far-leg motion stage.

One 650-step CPU fit uses six walking frames 0, 12, 24, 36, 48, 63 plus 37 synthetic poses:
neutral and independent ±15° local-axis rotations of Hip, both thighs/calves and
Waist. The other walking frames and 21 saved challenge poses are excluded from
the optimizer. They are reused development cases, not a fresh independent
benchmark or a claim that the neural inference pose bank was consumed.

| Patch incident-edge measurement | Original bind | Coupled fit |
| --- | ---: | ---: |
| Walk maximum stretch | 3.865× | 1.986× |
| Walk p99 stretch | 1.786× | 1.553× |
| Walk minimum edge-length ratio | .242 | .221 |
| Walk p01 edge-length ratio | .539 | .595 |
| Probe maximum stretch | 7.562× | 5.314× |
| Probe p99 stretch | 1.463× | 1.452× |
| Probe minimum edge-length ratio | .363 | .276 |
| Probe p01 edge-length ratio | .746 | .755 |

Every walking frame's regional maximum improves, including the excluded frames.
Ten individual frames have a worse regional p99 despite the aggregate improvement.
Maximum altered-vertex displacement is .01699 units on the walk and .03118 on the
probes. Overall probe stretch improves, but `R_arm_lift` and `R_arm_twist` maxima
regress. Worst compression also worsens in both cohorts. Thus the patch is retained
for the current walk, but is not a generally qualified bind. The full walking mesh
still has a 3.091× maximum edge outside this patch; this repair does not approve the
whole garment.

## Actual rig, rendering and validation

The original GLB's vertices and old weights are matched before applying the patch.
Geometry and materials are retained. The static rig is exported and reimported;
it has 9,711 vertices after two additional splits, 9,862 triangles and at most four
influences. Triangle-corner geometry matches within 1e−6. Export prunes tiny weights
and renormalizes, producing a maximum weight difference 5.11e−5. On all 64 frozen
walking poses, maximum reimported surface difference is 2.59e−6 units, or .000190%
of the diagonal, below the existing .01% surface tolerance. This is measured
lossy parity, not exact-weight identity or an animation/engine roundtrip.

The first preview matching implementation was stopped because its fallback
performed repeated Python nearest-neighbor scans. Replacing that lookup with a
KD-tree changed tooling only; the matched coordinates and original weights are
verified before every patch application.

Codex agent, 2026-09-12, inspected source/before/after phase sheets, the orthogonal
view, a dense 16-phase front sequence and an isolated seam comparison at frame 14.
The seam contour is less pulled apart in that inspected view. The final comparison
shows the original contact candidate versus the combined far-foot and binding
candidate. Isolated stage comparisons and metrics retain attribution. Videos are
packaged at normal and half speed and fully decoded for integrity. Continuous
realtime playback, full self-collision and target-engine behavior were not reviewed.

| Stage | Decision | Reason |
| --- | --- | --- |
| Intent / rig | needs_review | Same target; static export parity checked, general bind unqualified. |
| Source / visibility | needs_review | Partial far toe and inferred depth/contact assumptions. |
| Whole-body motion | needs_review | Far-foot match improves; existing upper-body limitations persist. |
| Contacts / temporal behavior | needs_review | Tiny penetration retained; inferred belt residual worsens. |
| Deformation / challenge poses | needs_review | Current-walk seam improves; compression and two probe maxima regress. |
| Ending / loop | not_checked | No new seam or exact hold review. |
| Export / engine | needs_review | Static-rig reimport checked; no animated export or engine approval. |

Technical representation and artifact checks pass. Overall status remains
`needs_review`, approved animation export is false. User acceptance has not been
requested or inferred. Do not promote this fit into shared defaults.

## Reproduction and next evidence

Use `.venv/bin/python` for `salvage_walk_far_foot.py` and its audit/review helpers,
then `salvage_walk_crotch_fit.py`. The rejected `salvage_walk_crotch_bind.py` remains
reproducible separately. Blender runs `render_salvage_walk_crotch_fit.py` to apply
the patch and export/render. Reimport with `animagic/blender/export_rig_data.py`,
then run `audit_salvage_walk_crotch_roundtrip.py`, the final review/closeup helpers
and `finalize_salvage_walk_far_and_seam.py`. Fit scripts refuse to overwrite
completed candidates.

Next broader qualification should focus on the two regressing probes, compression
and untouched garment regions on frozen motion. For another motion iteration,
retain source fidelity and inferred contact residual as separate objectives rather
than restoring the old depth restriction or silently treating priors as truth.
