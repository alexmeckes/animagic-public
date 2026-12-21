# Known crouch recovery on the SkinTokens dog

**Result: a real front-elbow range error and missing intermediate-joint evidence
are isolated. Recovery improves substantially on the synthetic control; the
original AI hop remains rejected.** No new GPU, video, SkinTokens or TypeSafe
inference. The calibrated 31-bone rig, mesh, pivots, hierarchy and weights stay
fixed throughout.

## Known-pose control

`experiments/dog_crouch_control.py` authors a five-pose modest crouch on the same
rig using sagittal leg IK. The torso lowers by 0, .02, .045, .025 and 0 model
units. These are arbitrary rig coordinates, not established meters. Four foot
joint pivots remain within 1.27e-7 units of their neutral locations and foot axes
remain level. Actual skin contact is a separate, unqualified property. Agent
inspection of the deepest pose in source and quarter views finds a coherent
crouch with some skin creasing; it is kinematic ground truth, not a qualified
canine animation.

The nine existing torso/paw/nose/tail markers are evaluated from this known pose
and projected through one exact virtual camera. **Both their 2D projections and
their exact body-relative 3D locations are supplied to the fitter.** This is
privileged evidence, including hidden points, for a solver control. It does not
test a detector, camera estimation, noisy inferred depth or real-video visibility.

The original and corrected fits use the same neutral initialization policy,
camera, marker definitions, objectives and budgets: 120 body + 320 joint
iterations, followed by the existing 320-iteration orientation correction.
The five control slots are numbered 0–4 in authoring/observations; inherited
solver arrays retain their old 15–19 index labels. Those labels do not make
this synthetic control samples from the AI video.

## The range error

The hop fitter grouped front elbows with hind knees under rest-axis X limits
**[-10°, 140°]**. The authored planted crouch needs front elbow rotations down
to **-56.86°**, which that box cannot represent. Only front elbows violate the
original bounds in this control. The earlier front-leg experiment had used
[-110°, 20°]; one comparison changes only these two front-elbow ranges to that
case-specific prior. Bone positions, axes and lengths remain unchanged.

Correcting the range helps, but the hind knees/hocks still move about .05 model
units away from truth while the paw locations remain close. This motivates
one bounded follow-up: add six exact **2D** elbow/knee/hock projections, with no
new intermediate-joint 3D targets, no changed objective coefficients and the
same budgets. Hidden-joint identities remain available in this oracle control.
Providing those ideal observations is not an implemented animal landmark detector.

| Final orientation fit | Original bounds | Elbow range corrected | + Six limb points |
| --- | ---: | ---: | ---: |
| Joint RMS error / model height | 2.90% | 1.79% | **0.364%** |
| Skin p95 position error / height | 6.87% | 3.49% | **0.822%** |
| Marker reprojection p95 | 1.32px | 1.88px | .99px |
| Maximum paw rotation error | 38.44° | 9.00° | 11.03° |
| Neutral-pose maximum skin error | .000326 | .000177 | .000119 |

The final candidate passes the declared joint (1%H), skin (1.5%H) and pixel
(2px) criteria. It **fails** the 10° maximum paw-angle and 1e-5 neutral-pose
criteria. No threshold was loosened. The original orientation prior remains
active only in slots 0, 3 and 4; the worst residual paw angle is in slot 2.
This fixed control isolates observations/ranges and does not test a revised
support-phase model or exact boundary anchoring.

The old fitter's 1.32px image match despite large 3D error is evidence that low
reprojection error cannot approve the skeleton. The additional joint observations
reduce joint RMS by about 87% relative to the old range, with remaining small
errors retained. Actual-armature renders show a much closer bend; the skin is
not changed to manufacture that agreement.

## Bounded transfer to the original hop

`experiments/dog_hop_elbow_bounds.py` tests only the front-elbow range correction
on the original five AI-hop samples. The nine agent-annotated source markers,
uncertain 3D clues, calibrated weights, estimated camera and fitting budgets are
the same as the previous calibration refit. **No extra limb observations are
added to the real video in this experiment.**

Source p95 error changes from 49.17 to 48.14px, and final front-left sole-axis
tilt improves from 69.6° to 41.9°. The landing remains over-compressed and the
front-left paw is still incorrectly oriented. Seven regions fail their
baseline×1.10+.01 strain comparison at one or more poses: belly, both front paws,
both front collars, hind-right paw and hind-right collar. This candidate is
rejected as a motion/deformation repair, despite the narrow pose improvements.

Its actual exported mesh retains one skin, 31 bones, one 2/3-second diagnostic
action and zero morphs. Original texture pixels are preserved. Native bone/skin
evaluation and Blender GLB reimport at 41 timestamps/60fps pass; maximum reimport
error is 6.33e-5. Independent Godot 4.7 headless bone evaluation and imported-bind
CPU skinning has maximum error **6.86e-5**, below 1e-4. Export sampling is 192fps,
resampling the same five fitted poses. No full-action, loop, floor/contact,
collision or rendered game-engine acceptance is claimed.

## Review, artifacts and workflow consequence

Artifacts: `experiments/out/dog_crouch_control/`. `control-*-slow.gif` and native/
slow MP4s show known synthetic pose / old fitter / corrected range / additional
limb observations. Separate `hop-*` comparisons show AI source / prior calibrated
fit / range-only replay. `hop-bones-*` adds the actual exported joint hierarchy.
GIF repetition is inspection playback, not a qualified loop. Agent review covers
all five control poses from the opposite side and the deepest source-view
comparison, all five real-hop poses in source/opposite views, and the full-size
landing. This is ordered-frame review, not independent real-time playback review.

The hash-bound `workflow-review.json` separates technical export passes from the
remaining motion/deformation rejection. No user acceptance is inferred. A NumPy
advanced-indexing error in the initial synthetic toe-direction array was fixed
before the orientation solve ran; the failed log/data and completed first fit
are preserved. No algorithm or budget sweep was performed.

Apply these lessons before another AI fit:

- Check **signed bend direction and reachable poses**, not just absolute axis
  alignment or whether the solver can hit its bounds. Front elbows and rear
  knees need separately reviewed roles/ranges.
- Include intermediate joints and foot orientation in the observation contract.
  Paw centers alone do not determine a limb's bend. Treat unavailable joints as
  missing, rather than claiming this all-visible oracle test solves occlusion.
- Preserve the SkinTokens rig and frozen calibrated skin. The next real-hop
  experiment should supply reviewed visible elbow/knee/hock observations with
  confidence/visibility, then evaluate support-aware fitting separately.
- Use phase-appropriate support and explicit boundary constraints in their own
  tests; passing the current position criteria does not waive the angle or
  neutral-pose failure. Do not rerun unchanged GPU reconstruction for these
  demonstrated fitting/evidence problems.

This is a tested case-specific correction and diagnostic workflow, not a
promotion of universal animal joint limits or a complete automated hop solution.
