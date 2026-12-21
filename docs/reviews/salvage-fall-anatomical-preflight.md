# Salvage fall: anatomical correspondence before reconstruction

## Intent and provenance

Novel-motion video reconstruction on the same Salvage deckhand and five-second
natural/goofy fall, ending prone. Reuse the saved 22-joint conditioned SkinTokens
rig and five videos from the [additional-view trial](salvage-fall-multiview.md).
No rig, skin, source-video, generated-view or motion-solver changes.

This step is **after GPU generation of additional views, before tracking,
multiview fusion or another motion-reconstruction run**. It tests whether the
extra views supply identifiable anatomy. The existing R-DMesh adapter does not
consume these landmarks; they are not automatically new model inputs.

Actual new computation: local PyTorch MPS, grayscale DINOv2 ViT-S/14 with registers,
560-square inputs and a 40-by-40 descriptor grid. No new RunPod inference, fal,
CoTracker, R-DMesh or SkinTokens calls. Read-only pod inspection confirmed
`9863e71m70hkst` was `EXITED` at completion.

The [official model implementation](https://github.com/facebookresearch/dinov2)
is pinned to `7764ea0f912e53c92e82eb78a2a1631e92725fc8`.
Checkpoint SHA, Torch version, input hashes, thresholds and script hashes:

- `experiments/out/salvage_fall_anatomical/{protocol,model,report}.json`
- `experiments/out/salvage_fall_anatomical_bank/{protocol,report,comparison,workflow_review,pod_final}.json`

`workflow_review.json` binds reviewed reports and images to SHA-256 hashes.
These are first-frame diagnostics. The original source timing map is retained;
generated-container 10 FPS is not the source clock.

## Controlled hypotheses and results

The frozen color matcher found zero hidden-arm vertices in every generated view.
Its dense vertex counts are not directly comparable to coarse region counts.

1. **Grayscale local features plus rest geometry.** Pick visible rig surface
   proxies near shoulders, elbows, hands, hips, knees and feet. Transfer by
   descriptor similarity within a fixed rest-alignment radius. Reject weak,
   ambiguous, nonreciprocal and shared-patch matches.
2. **Homologous anatomical reference bank.** The first test missed every far
   hand. Pool references for each anatomical region from both limbs and all
   rest angles. Let the opposite limb supply appearance, retaining target-side
   identity from the spatial prior. Keep numeric rejection limits unchanged.
   Bank outputs are region seeds with no unique vertex ID.

Neither test detects internal joint centers. Matching is automatic after the
existing character-specific rig naming and camera setup; the six region types
per side are explicitly mapped to this rig's bone names. A separate wrist target
is omitted at this coarse patch resolution. No landmarks were manually clicked
or corrected.

| View | First feature proposals | Bank proposals | Bank far-arm proposals |
| --- | ---: | ---: | --- |
| Processed source | 4 | 4 | None; hidden at rest |
| Requested +60° | 7 | 5 | Hand |
| Requested +120° | 2 | 4 | Hand |
| Requested +180° | 0 | 2 | Hand |
| Requested +240° | 7 | 3 | Elbow, hand |
| Total | 20 | 18 | No complete arm chain |

There are 48 available rest landmarks; occluded landmarks remain unavailable.
First-method identity controls retained 48/48 within 28.8 pixels. A known affine
transform (0.88 scale, 34/45-pixel translation) plus 70/180 hue rotation tests
appearance changes with known positions. The first method retained 30/48;
the bank retained 28/48. All retained control proposals met the 28.8-pixel
tolerance; median errors were 8.68 and 9.79 pixels respectively. This is a coarse
diagnostic bound, not precision suitable for joint-center fitting.

The bank improves far-hand coverage while regressing overall coverage and
transformed-control coverage. Do not promote it as a replacement or combine the
best outcomes and claim a validated system. Controls are known transforms of
rest references, not held-out articulated motions or generated-view ground truth.

## Visual review and evidence limits

Codex inspected both tests' `initial_matches.jpg` and `control_matches.jpg`.
`salvage_fall_anatomical_bank/far_arm_preflight.jpg` isolates the far arm.
Green far-hand proposals lie on generated hand silhouettes in all four additional
angles. Red shoulder/elbow candidates remain rejected. Surface location, exact
material-point identity and joint center are separate claims.

| Evidence | Status |
| --- | --- |
| Transformed render controls | Known locations; retained matches within tolerance, missing matches counted |
| Far-hand proposals | Coarsely plausible first-frame locations; side inferred from camera prior |
| Near limbs, legs, torso | Mixed coverage; per-region failures retained in reports |
| Generated views and requested cameras | Inferred; not calibrated observations of hidden motion |
| Temporal tracking, impact occlusion and settling | Not tested; initial gate failed |
| True 3D joints and cross-view consistency | Unknown; no reconstruction or triangulation |

The second trial required a complete proposed far shoulder/elbow/hand chain in
at least two views, successful controls and visual review before temporal work.
It achieved zero complete chains. **Rejected for reconstruction constraints.**
No temporal tracking or solver run followed; absent coverage did not become
zero-error observations.

## Completion and next step

This preflight experiment is complete; a new animation is not. The rig remains
unqualified and earlier rejected motion/skin results retain their status.
Skeleton/contact, deformation, ending, export and engine checks are not performed
for this experiment. No user acceptance or shared-default promotion is inferred.

The next substantive hypothesis is a limb-chain estimator with explicit
anatomical supervision and articulated render controls. It needs left/right and
occlusion confidence plus a distinct joint-observation interface; region centers
must not masquerade as tracked mesh vertices. Demonstrate full arm coverage,
temporal continuity and camera consistency before using these views in recovery.

Reproduce from the repository root:

```sh
.venv/bin/python -m experiments.salvage_fall_anatomical
.venv/bin/python -m experiments.salvage_fall_anatomical_bank
.venv/bin/python -m experiments.review_salvage_anatomical
```

Each hypothesis uses one fixed configuration. Protocol changes require a new
output directory; feature caches avoid repeated extraction. Saved-case controls,
input-hash verification, compilation and whitespace checks were performed.
