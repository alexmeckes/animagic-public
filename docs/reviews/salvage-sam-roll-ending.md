# Salvage roll: ending jitter cleanup

The user positively reviewed the rigged roll and requested improvement to the
ending stutter. Preserve that exact baseline under `salvage_sam_roll/`; its
22-bone ConditionedRig, existing SkinTokens binding and native Blender action
are file-proven. This is novel-motion video reconstruction followed by local
post-transfer cleanup. No new video, GPU inference, rigging or skin repair ran.

The source and two target views show a rise and upright finish. Measured target
forearm changes peak at 22.785 degrees per frame after frame 96, and 17.734
degrees during the final second. Root steps in the final second stay around
0.002 units; the identified late stutter is primarily articulated rotation noise.
The reviewed video is evidence for the finishing action, not exact 3D joint truth.

One five-sample Gaussian sigma-1 filter operates on local rotation log charts
and root translation. It fades in over frames 96–108, preserving native samples
0–96 exactly. Hierarchical forward kinematics preserves bone lengths. A fixed
0.03-unit surface-deviation gate rejected the first result (0.052114). A separate
deterministic global correction-amplitude backoff, using 0.99 times the bound
divided by the measured deviation, retained 56.99% strength. No weight sweep or
threshold relaxation. The failed candidate remains in `salvage_sam_roll_end_cleanup/`.

The bounded candidate in `salvage_sam_roll_end_bounded/` passes all frozen gates:
angular acceleration RMS decreases 41.1%, skinned-surface acceleration RMS 39.8%,
maximum angular change from the baseline is 7.182 degrees and maximum surface
change is 0.029711 units. Root deviation is at most 0.001317 units. During the
last second, maximum rotation step falls to 12.351 degrees; residual jitter
remains. Both boot material-point step measurements improve, with no additional
floor lift. This does not establish correct foot contact.

The new native action has all 145 frames at 24 FPS. Actual baked joint error is
2.024e-7; mesh minimum Z is -1.192e-7. Half-frame ending floor checks pass with
minimum Z 0.001356. Quaternion signs are continuous and curves are linear;
prefix native samples are identical, but the earlier action's Bezier subframe
interpolation is not claimed identical. Baseline animation, preview and blend
hashes were rechecked unchanged. Sampled two-view inspection preserves the
standing transition and silhouette. Normal-speed and half-speed comparison
files are provided; continuous playback was not independently reviewed.

Deliverables: `comparison.mp4`, `ending-comparison.mp4`,
`ending-comparison-half-speed.mp4`, and `salvage-roll-end-cleanup.blend`.
The hash-bound workflow review leaves visual user acceptance pending. This is
a one-shot that ends standing, not a seamless loop back to the opening crouch.
No engine export, collision/deformation qualification or generalization claim.
The phase interval is an explicit reviewed case setting, not an automatic detector.
