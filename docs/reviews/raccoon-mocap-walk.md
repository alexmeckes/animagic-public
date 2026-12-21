# Nonhuman MoCapAnything trial: saved raccoon walk

**2026-09-15: partial recovery; reject both candidates for animation delivery.**
The user clarified that MoCapAnything is of interest for **nonhumans**, not as a
human SAM replacement. This trial runs the saved raccoon through the unchanged V2
model. It recovers some gait, tail movement and look-around behavior, but the
joint decoder distorts posture/paws and the learned rotations attenuate strides.
Do not treat the preceding human result as animal validation.

## Intent and frozen scope

- Novel-motion video reconstruction on the existing Hunyuan raccoon with its
  original 36-bone SkinTokens rig and original weights/materials.
- Same eight-second Omni walk-then-look-around video: 192 frames at 24 FPS, under
  `runs/raccoon-fresh/concepts/the-raccoon-walks-forward-at-a-relaxed-pace-on-a--side_high--tex/video/clip_00.mp4`.
- Outputs: `experiments/out/raccoon_mocap_walk/`.
- One full video inference and one 16-frame exact-reference control. No new video,
  human model, SAM pose conditioning, cloud GPU, SkinTokens run, contact solve,
  smoothing, posture repair or skin edit.
- Actual execution: local MPS BRIA, float32 DINOv2/T5/MoCapAnything, Blender skin
  previews, BVH decoding/roundtrip. Unchanged upstream commit
  `c99fb22c2f6001958c73c197065322b98ca0b93b` and model revision
  `4b8c28e69aea9e39610264818d83153d59219bd6`.
- This is **direct raccoon-rig-conditioned inference**, not an independently
  recovered canonical animal followed by target transfer. That alternative has
  not been established by this test.

## Prework and declared assumptions

The saved source uses colored tracking material, which is out of distribution
relative to ordinary animal footage. A fresh transparent three-quarter render
uses the same tracking material on the exact rest rig. Original source and
reference camera rotations remain separate; assuming the generated video keeps
the source camera is not calibrated camera recovery.

The automatic rig has names such as `bone_26`. A saved agent-authored semantic
map identifies front/hind limb chains, pelvis, spine, neck/head, ears and tail.
It changes only ordered T5 text features; original bone names, hierarchy, rest
offsets, skin and export mapping stay intact. Forelimb shoulder/elbow/wrist/paw/toe
and hindlimb hip/knee/hock/ankle/toe labels are anatomical priors from inspected
rest positions, not a learned automatic annotation. Upstream name cleaning merges
the numbered intermediate tail labels to `Tail`; that collision is recorded.

Twelve sampled source/crop phases and the reference were inspected before
inference. Foreground retains the body, visible paws, ears and tail; no mask
touches the image boundary. Far paws remain partially occluded. The source walks
for roughly five seconds and looks around afterward; it is not a closed loop.

## Evidence

| Diagnostic | Result | Limitation |
| --- | ---: | --- |
| Full 192-frame model prediction | 3.59 s after loading | Not complete pipeline latency |
| Foreground/input worker | 21.79 s | Includes local model setup and crop writes |
| Exact-reference joint error | 11.91% of body height | Already wrong before moving-video ambiguity |
| Exact-reference learned-FK error | 9.49% of body height | Rotations also fail to reproduce the reference exactly |
| Video raw bone-length error | median 18.03%, p95 54.92% | Learned points are not a consistent fixed-length skeleton |
| Geometric decoded length error | below `3e-16` units | Enforced by construction; does not establish correct motion |
| Geometric BVH roundtrip error | `1.66e-6` units | Serialization only |

During the first five seconds, learned-rotation FK retains approximately **36% of
the predicted front-paw movement range** and **45% of hind-paw range**. The range
is the norm of the per-axis bounding-box extent, averaged across the declared
paw/toe joints and normalized by body height. It is neither a gait-accuracy score
nor proof that the raw positions are correct. The joint-derived geometric output
retains much more of this motion. See `motion-coverage.json` for all regions and
separate walking/look-around phases.

Native skeleton samples 0, 48, 96, 144 and 191 expose both issues: raw joints
follow the changing pose more strongly but distort the initial neck/limbs; the
learned rotations hold a more rest-like quadruped shape and suppress strides.
Actual unchanged skin previews show raised/lengthened-looking neck posture,
curled paws and inaccurate support in the geometric version. The learned version
looks more stable in stills but does not preserve the full source performance.
Some skin defects predate this run; these previews cannot assign all deformation
error to either inference or SkinTokens alone.

Both decoded outputs preserve raw root-relative motion. Previews do not solve
floor placement, recover global root motion, or force the paws onto a ground
plane. Floating motion is not accepted contact recovery. Source tracking colors
are shown alongside naturally textured output meshes, with both camera views.

## Review decisions

| Stage | Decision |
| --- | --- |
| Rest/camera/input correspondence | Accepted for bounded diagnostic |
| Source action | Accepted for diagnostic; hidden paws uncertain |
| Raw model outputs | Finite and saved, not motion-qualified |
| Geometric whole-body motion | Rejected for delivery: neck/posture/paw errors |
| Learned-rotation whole-body motion | Rejected for delivery: stride suppression and pose mismatch |
| Skin/deformation, contact and settled ending | Unqualified |
| BVH serialization | Passed technically |
| GLB → Godot skin roundtrip | Passed technically; max surface error `3.73e-5` units over 192 native frames |
| GLB/Blender candidate | Diagnostic only; no production export approval |
| Animal/general-skeleton capability | Not established by this single test |

Agent reviews are sampled visual inspection and full-sequence numeric checks.
Videos/GIFs are generated for user playback, not recorded user acceptance.
Exact artifact hashes and final validation are in `workflow-review.json`.

## Consequence and next bounded hypothesis

Keep MoCapAnything exploration focused on nonhuman recovery, while SAM remains
the saved human route. Do not repair the skin around this rejected motion or
rerun the same model inputs expecting a different result.

The useful next comparison is cleaner animal input and a conventional quadruped
reference, evaluated on known rest/articulated poses first. This would test
whether tracking appearance and the custom generated anatomy/input contract are
limiting recovery. It remains a hypothesis: the current experiment does not
prove that normal animal footage or another rig would solve it. Separate raw
joint quality from learned rotation quality again; the latter is a visible loss
point here, but the former also fails the known-reference check.

## Reproduction and artifacts

Run `render_raccoon_mocap_reference.py`, then `raccoon_mocap_walk.py` stages
prepare/features/predict/decode, followed by `render_raccoon_mocap_result.py` and
`package_raccoon_mocap.py`. The shared isolated worker supplies the model runtime.
The feature stage requires an input review marked proceed; its recorded hashes
are verified in final validation. Use a new output identity
for new trials and preserve this attempt.

- `comparison.mp4/.gif`: labeled nonhuman source and both skinned outputs.
- `geometric/skeleton.mp4`, `learned/skeleton.mp4`: raw skeleton diagnostics.
- `raccoon-mocap-walk.blend/.glb`: rejected geometric-motion candidate for inspection.
- `protocol.json`, `joint-semantics.json`, `metrics.json`, `motion-coverage.json`,
  `render-audit.json`: provenance, assumptions and numeric evidence.
