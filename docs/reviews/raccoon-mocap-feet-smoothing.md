# Raccoon MoCapAnything: foot jitter cleanup

2026-09-15. The user reviewed the raccoon, said "its not that bad", and requested
smoother feet. That updates the practical direction: preserve the recovered gait
and improve its temporal motion. The preceding rejection was an agent delivery
assessment, not a user rejection. This feedback does not assert production or
contact acceptance.

## Scope and provenance

Post-recovery cleanup of the existing nonhuman video reconstruction. The frozen
baseline is `experiments/out/raccoon_mocap_walk/geometric/motion.npz`; original
36-bone SkinTokens rig, mesh, weights and materials remain unchanged. No new
inference, video, skinning or remote GPU calls. Eight-second walk then look-around,
24 fps source keys, 48 fps comparison/export; one-shot, not a closed walk cycle.

Candidate: `experiments/out/raccoon_mocap_feet_bounded/`. Four anatomical limb
chains use the prior explicit bone mapping. Body, head, tail, root translation
and source timing are protected exactly. This is local temporal cleanup, not
an anatomical, contact, root-motion or camera correction.

## Controlled trials

The first trial (`raccoon_mocap_feet_smooth/`) applied a zero-phase second-order
3 Hz Butterworth filter to continuous local quaternions, normalized and capped
at 10 degrees, followed by cubic quaternion interpolation. It reduced the 95th
percentile paw-surface jerk by 44–53% and retained 95–99% of stride range. However,
rotation caps alone allowed up to 9.88% of body height in paw displacement. It
failed the predeclared positional bounds and is preserved, not promoted.

The bounded fallback adds one constant correction gain per leg. A conservative
sum of rotational lever-arm bounds limits each selected paw patch to at most
3% of body height in native-key displacement. It does not search filter settings
or independently clamp each frame, which could introduce another temporal seam.
The actual changes are smaller than this conservative bound. Both attempts and
their exact executed cleanup scripts are retained.

The comparison baseline uses SLERP between original local rotations. The candidate
uses cubic quaternion interpolation on the cleaned leg chains only. Both are
evaluated at the same 48 fps. Source keys and interpolation effects are measured
separately in `stage-metrics.json`.

## Measurements

Paw surface patches are vertices with more than 55% summed weight on the distal
three bones of each chain. Their exact indices are saved. They are inferred
regions, not manually labeled soles or calibrated ground contacts.

| Paw | 48 fps jerk reduction | Walking range retained | Maximum native pose change / body height |
| --- | ---: | ---: | ---: |
| Front left | 37.1% | 99.6% | 1.00% |
| Front right | 34.0% | 100.4% | 1.01% |
| Hind left | 23.2% | 99.7% | 1.27% |
| Hind right | 28.2% | 98.9% | 0.88% |

Jerk here is the 95th percentile magnitude of the third finite difference of
skinned vertex positions divided by timestep cubed. It measures abrupt motion,
not true animation accuracy. Native-key filtering alone reduces this metric
by 8–11%; smooth interpolation accounts for much of the combined improvement.
Maximum subframe displacement is 2.74% of body height. Native body/head/tail
rotations and positions remain unchanged, as do bone lengths and skin weights.

The hind-left patch's lowest sampled point moves down by 0.00319 world units;
the other patches' minima rise slightly. No ground plane was recovered, so these
are surface-height changes, not a floor/contact pass. Paw curling, existing neck
posture and any sliding/support errors remain separate issues. More smoothing
cannot be assumed to fix them.

## Review and handoff

The bounded numeric cleanup gates pass. Retain as a conservative candidate for
user comparison; whole-body delivery, skin challenge poses, contact and looping
remain unqualified. No solver default is changed and no animal generalization is
claimed. Source-pose changes are bounded; source accuracy has no independent 3D
ground truth. Skeleton overlays and matching actual-mesh views support visual
review; exact final review and export evidence are saved alongside the candidate.

Godot 4.7 imported the final GLB and sampled 765 poses at 96 fps. All 383 baked
48 fps poses reproduce the intended skin with maximum vertex error `3.73e-5`
world units. This passes export fidelity, not contact or gameplay quality.
Visual review sampled times 0, 2, 4, 6 and 7.96 seconds in both views. Paw poses
stay close to baseline. A side-view tail tip occasionally reaches the frame edge;
all four paw regions remain visible in the combined two-angle comparison.

Reproduce with `experiments/smooth_raccoon_mocap_feet.py
--bound-paw-displacement`, then `experiments/render_raccoon_mocap_feet.py` in
Blender and `experiments/package_raccoon_mocap_feet.py`. Use a new output directory
for another experiment; scripts fail on existing output to preserve this attempt.

Artifacts: `comparison.mp4`, `comparison-half-speed.mp4`,
`raccoon-mocap-feet-smooth.blend/.glb`, `protocol.json`, `metrics.json`,
`stage-metrics.json`, `render-audit.json` and `workflow-review.json`.
