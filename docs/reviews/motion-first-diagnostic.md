# Motion-first diagnostic: mannequin and same-skin run control

2026-09-13. User approved the new [motion-first direction](../motion-first-direction.md).
This first diagnostic isolates current motion and transfer; it does not establish
an independent canonical-human recovery backend.

## Frozen test

Three inputs: cached geometric-decoder fall (64keys at12.8FPS), retained bounded
root/contact fall (120keys at24FPS), and previously extracted Soldier Run (84keys
at24FPS, authored0.7second cycle). Opening-reference corrections are excluded.
No new model inference, generated video, GPU job, optimization or SkinTokens run.

The mannequin inherits Soldier rest proportions at0.5scale with22 explicitly mapped
joints and a rigid primitive display. It has no learned skin, anatomical mass model,
or physical collision system. The actual target is the current original conditioned
SkinTokens deckhand rig, with geometry, materials, skin and bone locations unchanged.
This avoids substituting the different bind used in the earlier attractive run.

Each input passes through the existing `reference_motion.retarget` helper into the
mannequin skeleton, then through that same helper into the target. The explicit
anatomical mapping is shared by all three target transfers. World delta rotations
and primary limb directions transfer with declared rest-axis correction and fixed
bone lengths. Root offsets are scaled by leg length and horizontally centered.
No contact registration, clearance correction or animation optimization is applied.

The fall remains target-conditioned inference, retargeted for inspection. Its
mannequin rendition is not evidence of successful inference on a standard human
skeleton, nor does it establish a second independent estimate from the source.
The known-run control tests transfer on running, not on a matched known-3D fall.

## Numeric isolation

- Eight primary limb-segment direction errors stay below1.5e−6degrees in every
  source-to-mannequin and mannequin-to-target transfer.
- Target bone lengths agree with the frozen rig within1.4e−16rigunits.
- For both falls, transferring to the mannequin and back changes rotation by less
  than4.6e−7degrees. Thus the target opening lean is not introduced by this transfer.
- The decoded fall has exactly zero root travel before and after transfer. The
  missing fall trajectory is already a property of the decoded motion.
- Opening decoded waist/head rotation differs from the neutral rest convention
  by26.39°/36.48°. Root/contact recovery leaves32.73°/34.65°. These are total
  orientation distances, not isolated forward pitch measurements.
- The known run exposes target-mesh distortion even with complete3D motion:
  worst edge stretch is5.53×rest; minimum edge ratio0.0142. These key-sample
  values identify unresolved deformation, not a complete skin diagnosis.

Floor errors are also retained in `mesh-metrics.json`. This transfer has no
contact adaptation, so its ground errors cannot be used as a new acceptance
claim or directly substituted for earlier registered run results. The known
run has purposeful dynamic lean; comparing its first orientation to neutral
would not establish posture error.

## Visual evidence and interpretation

Two fixed world-camera views, fitted to all three trajectories, show the human-proportion rigid mannequin alongside
the actual character, with native-time source video in the comparison. Both fall
variants visibly retain the tilted head, leaning torso and awkward limb placement
on the mannequin. The decoded variant also retains absent root descent. Skin
therefore cannot be the sole cause of these motion errors.

The run control retains recognizable alternating arm/leg coordination on the
mannequin and after transfer. The character mesh visibly folds/distorts, and
unadapted contacts remain an issue. A complete source motion helps isolate the
remaining target problems; it does not certify the character or the transfer as
contact-correct, collision-free or production-ready.

Agent review uses sampled opening, run-cycle and fall phases from both cameras.
Full normal/half-speed videos are decoded to verify timing and integrity. No
independent continuous-playback review, exported-animation reimport, or target
engine test is claimed. The Blender render asserts actual posed bone heads
against the target arrays to1e−5rigunits on every rendered frame. Diagnostic
`.blend` stores the final posed scene, not a baked animation deliverable.

## Decisions and next step

- Keep the diagnostic separation and the user-approved direction.
- Current fall motion remains rejected before target-skin improvement work.
- Current conditioned skin remains unqualified; the run control does not waive it.
- No new correction, retargeting default or inference backend is promoted.
- Next: evaluate an independent human-motion recovery route on the same short
  source segment, using this mannequin convention and explicit camera/root
  assumptions. Establish a matched known3Dfall control before claiming robust
  fall recovery. Backend selection and that independent inference are not yet done.

Artifacts under `experiments/out/motion_first_diagnostic/`: protocol/input hashes,
`transfer-metrics.json`, `mesh-metrics.json`, mannequin anatomy, three pairs of
motion arrays, diagnostic BVHs, two-view normal/slow source comparisons, phase
sheets, `render-audit.json`, `media-validation.json`, `diagnostic.blend`, and
hash-bound `review.json`. All older failed candidates remain intact.

Reproduce numeric transfer with `experiments/motion_first_diagnostic.py`, renders
with background Blender running `experiments/render_motion_first.py`, and source
comparisons with `experiments/review_motion_first.py`. Use a new output location
for a new hypothesis; the numeric preparation refuses existing case directories.

The initial render framing clipped the long mannequin limbs during the fall. Only
the cameras were widened using the union of all three trajectories and renders
were repeated; motion arrays, transfer and skin were unchanged. The original
render log is retained.
