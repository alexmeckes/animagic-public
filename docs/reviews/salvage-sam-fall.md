# SAM human fall on the Salvage character

September 15, 2026. The user explicitly requested trying the recovered human motion
on Salvage now. This is a diagnostic target transfer with known source/contact
limitations, not retroactive acceptance of the upstream motion or prior rejected
Salvage animations.

## Pipeline and frozen inputs

The path is AI human video → SAM-Body4D → clip-wide camera → bounded root smoothing
→ geometric proportion transfer → separate target-floor correction. The source is
the 144-frame, 24 FPS `human-fall-root` candidate. The target is the existing
`runs/salvage-conditioned-tumble/rig/rigged.glb` and its original conditioned
SkinTokens binding/materials. No GPU inference, new SkinTokens, procedural action
replacement or skin edit ran in this transfer.

The case is `experiments/out/salvage_sam_fall/`. Its protocol binds the source
review, raw manifest and rig hashes. The original camera, root and transfer
candidates are preserved. Source poses remain unchanged by this stage.

## Explicit mapping and assumptions

The adapter maps MHR70 hip, knee, ankle, toe, shoulder, elbow and wrist landmarks
to Salvage's 22-bone hierarchy. Spine and clavicle pivots are interpolated from
hip/neck/shoulder landmarks using target-rest proportions. The head pivot lies
halfway from the neck landmark to the ear midpoint; the head orientation uses
the ear line and nose direction. These are mapping assumptions, not recovered
native joint correspondences. Hands and toes inherit parent orientation where
their leaf twist is unobserved; there is no finger rig.

The common geometric decoder preserves target bone lengths and observed limb
directions. One constant yaw aligns the opening hip axis to target left/right.
Camera-up remains the display-up prior: there is no per-frame upright correction
or calibrated gravity claim. Root travel is scaled by leg length (factor 0.3001),
with one initial vertical mesh/sole registration. Human and target preview panels
are independently framed at fixed cameras; they are not calibrated source overlays.

The existing known-run human control passes through this same geometric transfer
function, with its known head orientation. This provides a diagnostic control for
the transfer stage, not known fall ground truth. Neutral bind reconstruction is
also checked. No shared solver defaults are promoted.

## Direct transfer and one floor adaptation

The direct transfer preserves limb directions to approximately 0.000002 degrees
and bone lengths to numerical precision. Its opening torso is 3.7–4.3 degrees
from display-up. Salvage's larger torso penetrates the preview plane by up to
0.0521 model units during the fall. The raw transfer is retained in `fall.npz`.

One separate adaptation adds only enough vertical translation to keep the
target's actual skinned mesh above that plane. It never lowers the body, changes
joint rotations or horizontal travel, or forces an airborne body down. Maximum
lift is 0.0521 units. Its maximum frame-to-frame change is 0.0270 at frame 59:
this is a temporal tradeoff to review, not a free improvement in motion fidelity.

The bound is validated against the imported Blender mesh at every frame, not
only the analytical skin approximation. Minimum vertex height is within
1.2e-7 units of zero. This qualifies the chosen mesh/plane nonpenetration check,
not hand placement, multi-contact support, physical balance or source-ground
calibration. The corrected motion is `fall-floor.npz`; all bone rotations and
horizontal root motion remain identical to the direct transfer.

## Visual review and decisions

Codex inspected target frames 0, 64 and 96 from the side and frames 64 and 96
from the other view. Salvage retains the upright opening, forward reach and prone
ending. The original material and binding remain recognizable. Palm orientation
and hand support are imperfect during the catch; self-intersection, close-up
deformation and continuous temporal quality are not fully qualified.

The known-run control was rendered for all 84 native frames and inspected at
frames 20 and 60. It retains recognizable running poses in those samples. This
is not a complete perceptual acceptance or held-out generalization result.
All reviews are sampled-image agent judgments; native playback is supplied for
the user's assessment. No user acceptance is inferred.

Decisions: technical transfer and bake checks pass; retain the target preview
for review; motion/contact/deformation remain `needs_review`; engine/export
qualification is `not_checked`. Keep upstream rejections and limitations intact.
The next useful character-specific work is palm/forearm orientation and reach
adaptation under the already frozen motion, with the floor-lift timing visible.

## Deliverables and verification

- `comparison.mp4`: source, recovered human and Salvage from two views, 144 frames
  at native 24 FPS.
- `transfer-before-after.mp4`: direct transfer versus the target-floor correction.
- `salvage-fall.blend`: original character, materials and binding with the native
  action `SAM Human Fall - Salvage diagnostic`, frames 1–144.
- `known-run.mp4`: the same transfer stage on the saved known-motion control.
- `transfer-audit.json`, `floor-adaptation.json`, `render-audit.json` and
  hash-bound `workflow-review.json`: scope, metrics and artifact evidence.

All 144 baked integer-frame joint positions agree with the requested pose within
1.5e-7 units. No GLB animation roundtrip, target-engine playback or subframe
interpolation acceptance is claimed. The native Blender action is an inspectable
animation, unlike the earlier static human inspection blends.

Reproduction scripts: `experiments/transfer_sam_salvage.py`,
`experiments/render_sam_salvage.py` and `experiments/package_sam_salvage.py`.
The transfer script refuses to overwrite an existing candidate.
