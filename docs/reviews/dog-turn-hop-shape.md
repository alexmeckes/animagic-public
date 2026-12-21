# Turning hop: bounded shape repair

2026-09-18. **Rejected before original-mesh transfer.** The earlier successful
hurdle shape solver reduces surface stretching but does not restore this dog's
body or source pose. This is a dense recovered surface, not a rigged game asset.

Reused the exact local/global shape solver and settings: four-hop neighborhoods,
data weight 0.03, maximum20 iterations. The reference is the intact opening
ActionMesh recovery, not the original textured dog. No video, GPU inference,
heading correction, temporal smoothing, rig fitting or original-mesh transfer ran.
The source, prior rejected recovery and earlier good hurdle result remain unchanged.

At the final frame, edges longer than twice their opening length fall from19.56%
to3.30%, and edge-length ratio p95 falls from6.01 to1.74. Nevertheless, the torso
remains twisted, limbs cross and the tail is distorted. Maximum vertex correction
is0.992 opening body heights; lower strain does not establish correct motion.

All31 native poses were inspected beside source frames from opposing sides and a
quarter view. Opening/crouch remain recognizable; frame17 onward still fails.
The actual-dog rigid transform control has maximum coordinate error3.1e-14;
frame0 and face connectivity are unchanged. Frames1–30 reached the20-iteration
budget without convergence. This bounds the result; it does not prove that a
converged or different constrained reconstruction cannot work.

Artifacts: experiments/out/dog_turn_hop_shape/. Three source/raw/repair comparison
MP4s and GIFs contain31 frames at6fps. Full MP4 decoding passed. Protocol,
measurements, controls, executed script copies, validation and hash-bound agent
review are saved. No user acceptance is inferred and no solver defaults changed.

## Preventing recurrence: proposed intervention

The saved upstream decoder predicts vertex displacements and stores each decoded
window in MeshBank; earlier predicted meshes become later anchors. Unchanged
face connectivity alone cannot prevent extreme stretching or self-crossing.
Damage propagation is possible, but the first cause in this clip remains unisolated.

A bounded next test should constrain geometry during window reconstruction,
before storing or reusing an anchor, using the saved motion latents and source.
Preserve a clean rest-shape reference, allow coherent local rotations, and measure
stretch/collapse as well as source-pose fidelity. A quality gate can prevent a bad
anchor from propagating; it cannot supply missing motion or count as a repair.
Save raw per-window predictions to locate the first failure. This proposal is not
implemented or validated. Prior overlap and last-write anchor trials already
show that blindly replacing an anchor is insufficient. Do not repeat that sweep.

The subsequent [decoder-boundary trial](dog-turn-hop-constrained.md) tests the
proposal above and also fails. Verified corrected anchors yield essentially the
same damaged body as posthoc repair; neither candidate qualifies for transfer.
