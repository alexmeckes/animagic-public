# Salvage game-suite stutter reduction

User requested less stutter in the four fresh game actions. This continues the
video-reconstruction path with the same recovered motion, original conditioned
SkinTokens rig, weights, source timing and loop boundaries. No GPU/video/rigging
run. The immutable baseline is `experiments/out/salvage_sam_game_suite`; the new
candidate is `experiments/out/salvage_sam_game_suite_smooth`.

## Trial and rejection

Tested one local-pose second-difference cleanup (weight1.5), capped at3degrees
for legs,2 for trunk and5 for arms, with root changes capped at0.002H. Jump root
keys and takeoff/landing rotation keys were protected. Normalized quaternion
cubic interpolation bakes the result at120fps; FK preserves bone lengths.
The trial records motion edits and interpolation separately from old linear
playback. This is a bounded diagnostic bundle, not an inferred physical prior.

Rejected bounded pose edits for walk and jump: walk floor penetration became
0.535%H, exceeding the existing0.5%H gate; jump hand displacement reached3.86%H,
exceeding the declared3%H joint bound. Those outputs and executed code remain in
`rejected-bounded-fit/`. The changed hypothesis for those two actions is smooth
interpolation only, preserving every original24fps pose to numerical precision.
Run/use retain the bounded edits. No parameter sweep was performed.

## Actual engine result

All five combined actions pass Godot roundtrip at their120fps keys. Matched60fps
Godot sampling covers three walk/run repetitions and the full jump/use actions,
with unchanged skin and complete-triangle arm/body crossing regions. The measured
RMS surface-jerk reduction is31.0% walk,75.6% run,34.0% jump and93.1% use. These
are temporal metrics, not percentages of subjective quality or source accuracy.

Maximum before/after surface displacement at matched engine samples is0.74%H
walk,2.79%H run,2.42%H jump and2.82%H use. Walk/jump source key poses are unchanged;
their subframe paths differ. Floor penetration improves for walk, remains absent
for run, and increases by0.000741 target units for jump and0.0000527 for use.
All remain within the existing0.5%H penetration tolerance. Floating persists;
this pass does not establish correct foot support or no-slip.

Arm/body crossing pair counts increase slightly for walk/run/jump (largest
regional increase1.60% in run's right arm) and decrease for use. Those are retained
regressions, not a collision-free claim. Use's maximum button distance improves
slightly from0.13563 to0.13445 units, still clearly failing interaction contact.

The actual18.3-second Godot capture retains action timing and0.18-second blends.
Sampled before/after views retain the broad gestures and silhouettes. Normal and
half-speed synchronized comparison videos are saved. Agent visual review is
sampled, with no claim of exhaustive perceptual approval or user acceptance.
`workflow-review.json` binds the review to final assets and videos.

## Reproduction and delivery

Run `experiments/smooth_sam_game_suite.py`, then the parameterized
`assemble_sam_game_suite.py -- experiments/out/salvage_sam_game_suite_smooth`
inside Blender. Check the combined export with `check_sam_game_suite.py` and
matched playback with `check_sam_game_smoothing.py`. Use the candidate's Godot
project with120fps import/bake; the old24fps importer would discard fidelity
needed for dense playback in consumers that resample.

Retain as a smoother diagnostic candidate. Foot/prop contact adaptation remains
the next separate problem. No production acceptance or default promotion.
