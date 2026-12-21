# Salvage fall: opening reference and phase rejection

The opening torso slump is removed by an explicit reference hold. The complete
fall remains rejected: the transition still trades source agreement and foot
contact for posture, and the later landing retains its existing defects.
This is a scoped workflow improvement, not a qualified automated animation.

## Intent, evidence and implementation

Active target remains the Salvage deckhand natural fall, novel-motion video
reconstruction, 120 keys at24FPS. Z-up rig coordinates, −Y forward, original
9709-vertex conditioned SkinTokens rig and material/skin data unchanged. Source,
rig, camera and manual observations reuse the retained root/contact recovery.
No new video, neural prediction, GPU fit or SkinTokens run. The first replay
recomputed the CPU landing solve because its saved contract predated the current
separate review stage. Its R and position arrays reproduced the baseline exactly;
`recovery-parity.json` records this. The follow-up reused that solve by hash.

Observed: the source stays nearly still through frame8, then starts stepping.
The source-camera reference mesh is upright. Prior: that initial interval is
approximated as a static reference hold; its 3D orientations, hidden side and
root location are supplied by the rig reference, not inferred from video. Source
landmarks remain approximate material/anatomical correspondences. The neutral
reference has outward arms; this work does not establish a relaxed idle pose.

The optional `opening_pose` stage follows contact/root recovery. It anchors the
whole opening to a pinned reference and releases it with a quintic blend toward
the recovered motion, using FK for the complete hierarchy. No individual joint
translations, skin repair or new physics/contact solve. Source timing and all
motion keys from frame32 (1.333s) onward stay exactly unchanged. Global reference
orientation is an explicit prior, not a neutral-offset model correction.

Opening phase checks cover Hip, Waist, Spine01, Spine02, Neck and Head through
frame8, with a12degree orientation-distance limit declared before the trial.
Actual export checks compare all ordered triangle corners against the reference,
including33samples at96FPS through frame8, with a0.5%-of-diagonal tolerance.
Both checks fail independently of whole-clip averages and withhold approval.
The exported check is integrated in `check-motion` as well as concept execution.

## Bounded attempts and retained failures

1. Constant frame-zero orientation offsets, held toframe8 and released byframe32:
   rejected before export. The frame-zero pose was correct but unwanted Hip/
   Waist/Spine01 motion reached14.7–17.9degrees during the nearly static opening.
   Saved under `salvage_opening_reference/rejected-constant-offset`.
2. Full-body static reference hold throughframe8, released byframe32: the opening
   passes, but blending suppresses the first step. Frame15 source error worsens
   from13.29 to51.81px. Retained as a rejected comparison.
3. Keep the torso release atframe32, but release root and non-posture bone
   orientations byframe16. Frame15 error improves to38.79px relative to attempt2,
   still worse than baseline; transition floor penetration also worsens. This
   follow-up is the latest opening-posture preview, not an approved replacement.

No parameter sweep or additional fit followed these findings. Splitting release
schedules is now available explicitly; it is not promoted as a shared default.

## Comparable measurements

Source errors are common native source annotations. Frame8 is excluded from the
original contact fit, but these are reused development observations, not unseen
3D truth. Orientation errors measure total global rotation difference, not pure
forward pitch. The reference hold makes those orientations exact by construction.

| Measurement | Retained landing baseline | Full-body release | Earlier limb/root release |
| --- | ---: | ---: | ---: |
| Opening waist peak reference difference |37.98°|~0°|~0°|
| Opening neck peak reference difference |35.42°|~0°|~0°|
| Frame0 source mean |11.48px|18.53px|18.53px|
| Frame8 source mean |41.37px|16.04px|16.04px|
| Frame15 source mean |13.29px|51.81px|38.79px|
| Frame30 source mean |14.47px|14.53px|14.44px|
| All excluded-label mean |49.37px|43.81px|43.81px|
| Opening floor penetration peak |0.0641%diag|~0|~0|
| Transition floor penetration peak |0.0987%diag|0.1378%diag|0.3137%diag|

Do not use the improved excluded-label average to waive the first-step regression.
The latest preview retains original rotations and joint positions exactly from
frame32 onward. Actual GLB subframe corners after that boundary differ by at most
3.48e−7rigunits from the baseline, consistent with export precision.

## Validation and decisions

The actual-export opening reference check passes. Shared source visibility,
intersections, floor, acceleration and rig-correspondence failures remain. Ending
and surface export-roundtrip checks pass. Passing the opening does not approve
those other phases. Existing right-arm/body crossings remain, as do the original
binding/leg-body defects. No target-engine runtime qualification was performed.

Tests cover a non-neutral reference and a correct static starting trajectory,
recovery from a wrong initial orientation/root, exact later-motion preservation,
early limb/root release, fixed bone lengths, changed reference rejection, failed
opening approval gating, actual-mesh displacement and missing interval coverage.
These are local controls; no new unseen-character/video benchmark is claimed.

Two-camera actual-GLB phase sheets and complete normal/half-speed comparison
videos are saved for each exported candidate. Agent review inspects the sampled
opening, transition and landing images; full video decoding checks media integrity
and timing. This does not claim an independent continuous-playback or engine test.
The previously rejected baseline remains unchanged and rejected. New candidate
motion/deformation/visual decisions also remain rejected, with the opening-only
improvement stated separately. No user acceptance is inferred.

Artifacts:

- `experiments/out/salvage_opening_reference/`: rejected constant-offset attempt,
  full-body release candidate, protocol, pinned reference, stage and comparison
  diagnostics, actual export checks, media and CPU-replay parity.
- `experiments/out/salvage_opening_torso/`: latest phase profile, pipeline validation,
  actual two-camera render context, source/before/after normal/slow media,
  comparison metrics and hash-bound review evidence.
- [Stage configuration and limitations](../opening-pose.md).

Next repair: preserve the source step with coupled pelvis/foot support while
constraining torso posture. A global pose blend does not preserve foot placement;
repeatable opening checks now make that transition regression explicit. Do not
widen the opening interval or hold a T-pose through walking to hide the error.
