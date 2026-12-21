# Fresh human-first fall

The user approved a fresh animation using a normally proportioned human source,
SAM-Body4D recovery, and conditional transfer to the existing Salvage character.
This is the novel-motion video reconstruction path. Exact-intrinsics calibration
is deferred; no prior rejected motion becomes accepted by switching experiments.

## Source and bounded hypothesis

A realistic adult in fitted teal/charcoal clothing performs a short everyday
step-and-fall with a settled ending. A fixed camera, full-body framing and clear
floor are requested. These are generation instructions, not known calibration.
Different appearance, camera and motion realization accompany the human anatomy;
this is a practical route test, not a proportions-only ablation.

The first six-second Gemini Omni Flash 1.1 text-to-video source was rejected
before GPU inference: it walks right, slowly crouches, then lands back toward the
left. An unrequested tripod also appears. Its source, request and review remain
under `experiments/out/sam_body4d/human-fall-source-rejected/`.

One revised image-to-video source uses that same first frame and actor. The prompt
removes knees-first staging and specifies continuous forward travel through the
trip and landing. No source-generation sweep or automatic GPU run on a rejected
source. The revised trial lives under `experiments/out/sam_body4d/human-fall/`.

## Stage contracts

1. Review source timing, full-body identity, loss of balance, catch/landing,
   framing and ending before GPU recovery.
2. Run the existing SAM3 / enabled Diffusion-VAS / SAM3DBody MHR route once,
   preserving native frames and numeric predictions. Retain actual completion
   calls, masks, camera estimates and failures. Use cached A100 setup and stop
   the pod before handoff, with a 30-minute session cap.
3. Review source-facing and orthogonal recovered motion before target transfer.
   Generated camera level is a prior; camera-up is not measured gravity.
4. Only a useful recovered human action proceeds to the existing Salvage rig.
   No new SkinTokens, pose-patch sweep or skin repair is part of recovery.

Technical completion, source usability, human motion quality and target delivery
are separate decisions. All visual judgments are agent reviews unless the user
explicitly provides acceptance. Contacts, target skin, ending and export remain
unchecked until their exact artifacts are reviewed.

## Completed trial — September 14, 2026

The revised source passed agent review for diagnostic recovery: upright opening,
forward step/trip, hands-first catch and a settled prone ending. It remains a
gentle, somewhat staged AI fall with an unrequested tripod, not measured natural
motion. All 144 native frames at 24 FPS completed the full GPU route without
missing or nonfinite body predictions. There were five actual amodal segmentation
calls and zero RGB-completion calls. Shape and scale parameters remained constant.
The existing A100 session took 712 seconds including startup and retrieval and
ended stopped (`EXITED`). No new SkinTokens inference or target transfer ran.

The raw human is a useful motion candidate: inspected source-facing and
orthogonal samples preserve the upright opening, forward reach, bent support leg,
hand catch and face-down ending. The opening torso is about 4.35 degrees from
camera-up; this is not a calibrated world-gravity error. The landing still has
uncertain far-limb depth, wrist/foot orientation and floor contact. Review used
time-indexed sheets, a denser every-two-frame landing sequence (48–80), projected
joints and masks; native 24 FPS comparison playback is supplied for user review.
Do not describe the review as a complete real-time playback inspection or a
known-3D accuracy test.

**Keep the body candidate, but reject raw root/camera motion for target delivery.**
Focal estimates change only at frames 32, 64, 96 and 128, the processing-batch
boundaries. At frame 64 (2.67 seconds), focal length drops from 1438 to 1228 pixels
and predicted camera translation jumps 0.529 model units, mostly in depth.
Frame 32 has a 0.357-unit jump. These are not acceptable root trajectories for
Salvage, even though the source-facing pose samples look promising.

Source inspection localizes a concrete difference: the executed upstream
`scripts/offline_app.py` calls `process_image_with_mask` without `cam_int`.
The estimator consequently estimates and reuses intrinsics within each batch.
The upstream interactive `app.py` instead estimates once and passes the camera
through. The measured batch-boundary changes support this diagnosis; no rerun
has yet established how much a clip-wide camera repairs pose or trajectory.

Next bounded hypothesis: hold this source and the body configuration fixed, pass
one explicitly recorded camera estimate through the whole clip, and compare raw
root/pose changes, both review views and source fidelity against this immutable
baseline. This estimate is still a prior, not exact calibration. Review the
result before Salvage adaptation; do not smooth away the evidence or repair skin
around an unqualified trajectory. No solver defaults are promoted from this case.

The user approved this [clip-wide camera trial](human-fall-camera.md). Its outputs
are stored in a separate case; this raw baseline and its review remain unchanged.

## Evidence and stage decisions

The case folder is `experiments/out/sam_body4d/human-fall/`. Its
`workflow-review.json` binds the reviewed source, raw frame manifest, measurements
and preview hashes to the agent decisions. The source SHA-256 is
`702556a4978b9e483f757fcda9d251bc8155a765d966866fcedf4155db22d72b`.
The earlier rejected source is preserved separately; this new clip does not
invalidate prior user rejections of Salvage motion.

- Source: accepted for diagnostic recovery by Codex; no user acceptance inferred.
- Whole-body action: retained as a promising candidate, needs temporal/contact review.
- Root/camera and surface contacts: rejected for target delivery; contacts uncalibrated.
- Ending: sampled pose is settled; no loop claim.
- Target deformation, export roundtrip and engine playback: not checked.
- Generalization: not established; source anatomy, appearance, action and camera changed.

Reproduction scripts are `human_first_fall.py`, `execute_human_fall_sam.py`,
`measure_human_fall_sam.py`, `review_sam_body4d.py` and `compare_sam_body4d.py`
under `experiments/`. Executed GPU scripts and configuration are saved in the case.
