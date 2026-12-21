# Animation review: Salvage / jump / hand gap recovery

## Intent and provenance

- Codex agent, 2026-09-13; video-driven preprocessing for the existing authored
  turning jump on the original SkinTokens deckhand.
- Source,22 reviewed seeds, reserved frames, time budget and baseline tracking
  policy remain fixed in `profiles/observations/salvage-jump.json`.
- Baseline: `experiments/out/salvage_observation_preparation/proposals.json`.
- Candidate: `experiments/out/salvage_hand_reacquisition/proposals.json`.
- Local OpenCV and ffmpeg only. No fal/GPU, new source video, rigging, skin change,
  motion fit or Blender export.
- Reproduce: `animagic reacquire-video-hands profiles/observations/salvage-jump.json experiments/out/salvage_observation_preparation/proposals.json NEW_OUTPUT --point L_palm --point R_palm`.
- Evaluate saved output: `.venv/bin/python experiments/audit_hand_reacquisition.py`.

## Failing layer and bounded hypothesis

The baseline loses the left hand by frame3 on a forward/backward error, loses its
backward flight path by31, and loses later paths on appearance changes. Some of
these losses happen while the hand is visible. A single tracked center and a
fixed, unrotated seed patch cannot accommodate all changes of hand appearance.

Test a small group of foreground image features with a robust local similarity
transform and rotation/scale-compensated patch comparison. Keep the original
roundtrip/appearance thresholds and maximum track age. Stop on lost features,
inconsistent transforms or changed appearance. No threshold sweep or new labels.

Only previously missing hand slots may change. Disagreeing independent seed paths
stay missing; a new proposal that coincides with the other hand is also rejected.
These checks prevent specific ambiguity cases but cannot prove semantic identity:
two visually similar hands can switch without exactly colliding in image space.

## Results

- Added13 left-hand frame-points,57..69, from backward propagation of the existing
  reviewed frame76 seed. Right-hand coverage did not increase.
- Dense proposals:485 →498; gaps213 →200. All22 seeds, every previously available
  observation, all non-hand rows and reserved-frame flags are unchanged.
- Excluded manual left-palm references:0/9 →1/9 available. The newly available
  reserved frame60 is15.20px from the manual proxy, within its existing32px radius.
- Excluded right-palm references remain3/7 available. Most difficult hand evidence
  is still missing; improved aggregate coverage must not hide this.
- This does not replace more of the current48 fit point placements: none of the
  new points is at one of that fit's missing reference frames. No fit rerun.
- Existing automatic phase proposals are carried forward unchanged and remain
  rejected as replacements for the manually reviewed jump timing.

Sampled source overlays in `hand-review.jpg` were inspected at3,28,38,57,60,64,69,76.
The blue points at57,60,64,69 stay on the actor's left hand (screen right). Early
and airborne gaps remain explicit. This is source-point inspection, not continuous
animation playback or new animation-quality acceptance. Frame60 stays reserved.

## Controls and decisions

Known rotating/translating textured-patch controls test center preservation.
A disappearing patch remains missing through occlusion; a later known seed can
recover the visible reappearance. Independent-path disagreement and two identities
claiming the same feature are negative controls. Baseline rows remain immutable
and new points retain pending review and reserved metadata. The58 relevant tests
pass, including existing observation/admission, authored-motion and review checks.

Retain this opt-in gap-recovery method. Do not claim automatic hand recognition:
the added span extends an existing later seed, not detection of a lost hand from
scratch. Automatic source completeness, whole action, deformation, native bake,
engine playback and final delivery remain unqualified. No new user acceptance is
attributed to this experiment.

Exact source/configuration, baseline/candidate, code, evaluation and sampled-review
hashes are saved alongside the trial in `review-hashes.json` and `evaluation.json`.

## Next substantive test

Test fresh per-frame hand localization with explicit left/right correspondence,
reappearance and occlusion controls. Include both similar hands, forearm/face
confusion and a genuinely invisible hand. Require better coverage of the failed
jump phases without identity swaps before fitting new motion from those points.
Relaxing optical-flow thresholds alone would not address the identified failure.
