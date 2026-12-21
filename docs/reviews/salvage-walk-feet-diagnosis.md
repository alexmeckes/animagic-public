# Salvage walk: frozen leg motion versus boot deformation

The dominant floor-placement failure persists with completely rigid boots.
Skinning also changes boot shape, but it cannot explain or repair the observed
ankle placement and foot orientation by itself. This is a completed diagnosis,
not a repaired animation or a qualification of the binding.

## Intent, provenance and hypothesis

The user preferred the lower-arm candidate but found its feet strange. Inspect
that exact character and motion through a full approximate gait cycle and the
entire five-second clip. Video reconstruction remains the active path. Reuse the
conditioned SkinTokens rig, pose-aware compressed binding, single-reference
MoCapAnything prediction and local neutral/head/arm corrections. No new video,
GPU inference, multipose memory inference, binding fit or animation change ran.

Frozen input: `experiments/out/salvage_walk_arm_clearance/candidate.npz`.
Artifacts: `experiments/out/salvage_walk_feet_diagnosis/`.
The protocol records source/rig/camera/script hashes before the primary audit.
`review-hashes.json` binds this record, the input and reviewed outputs.

Hypothesis: transporting the original boot rigidly with the same ankle transform
separates floor behavior caused by motion from changes caused by deformation.
The control removes both weight blending and independent toe articulation. It
is not ground-truth walking, an alternate bind or a proposed production repair.

## Observations and controls

- All 64 model frames, 12.8 FPS, retain their source-frame correspondence.
- The highlighted interval is model frames 16–37, source 30–69: an approximate
  repeated gait phase selected from the source. It is not a certified contact
  interval or loop boundary. Full-clip metrics prevent a favorable selection.
- Boot regions are frozen vertices dominated by L foot/toe or R foot/toe weights:
  489 and 476 vertices. Cuffs dominated by calf weights are outside this region.
- Actual vertices use complete saved LBS weights. Rigid proxies use the same
  ankle position/rotation and original boot geometry. Boot-only drawings show
  only triangles entirely in the region, leaving an open cut at its boundary.
- Best rigid alignment of each actual boot to its original shape measures
  residual shape change independently of its overall orientation/translation.
- The floor is the rest-mesh bottom. Root travel is zero. Belt velocity, exact
  source contacts, hidden depth and source camera consistency remain unknown.
  Neither material-point sliding nor a physical no-slip condition was tested.
- X-ray bones and the diagnostic grid do not occlude below-floor geometry.
  Textured mesh frames are reused from the existing Blender-rendered candidate;
  proxy panels are simple camera-projected shaded triangles, not new exports.

## Results

Distances are rig units, not a calibrated real-world scale.

| Full clip measurement | L current | L rigid control | R current | R rigid control |
| --- | ---: | ---: | ---: | ---: |
| Worst floor height | −.011317 | −.011320 | −.055584 | −.055594 |
| Frames below floor by more than .005 | 5/64 | 5/64 | 49/64 | 49/64 |
| Highest boot minimum | .035503 | .035493 | .022206 | .022091 |

Across the highlighted step, the L boot minimum stays between +.00614 and +.03406;
it never reaches the assumed floor. The R boot is more than .005 below it in 14/22
frames. Rigidizing the boots preserves this asymmetric pattern.

The maximum difference between current and rigid boot-bottom height over all
frames is .00143 L and .00084 R. Peak sole-normal tilt is 40.7° L and 52.1° R;
peak ankle angular speed is 227°/s and 334°/s. These are diagnostics, not universal
limits or proof of which source frames should have a flat planted foot.

Residual shape error after best rigid alignment is .00217 RMS L and .00479 RMS R,
with maximum vertex error .01491 and .02001. Internal boot edges stretch up to 1.311×
and 1.361×; p99 is 1.127× and 1.095×. Deformation is real, particularly around the
upper boot, even though the sole-placement error survives its removal. This
analysis does not qualify the overalls, cuffs, knees or the whole leg binding.

## Supplemental ankle-position control

After the primary result, a deterministic additional diagnostic keeps the same
ankle trajectory but holds each rigid boot at its neutral global orientation.
This was an exploratory localization check, not an original frozen metric or a
second motion fit. It is not a plausible complete gait.

At the R boot's worst frame 13, current floor height is −.05558; neutral orientation
at that same ankle gives −.01402. Across the clip, this flat control still goes
more than .005 below the floor in 17 frames. Both ankle height and foot orientation
therefore contribute. Flattening the feet alone would leave a placement failure
and could erase intentional heel/toe roll.

## Review and decisions

Codex agent, 2026-09-12: inspected synchronized source, textured mesh with x-ray
leg skeleton, rigid-boot control and actual skinned-boot panels from both saved
cameras, the phase sheets and the full-clip height/shape chart. The visible
control comparison agrees with the numeric result: much of the odd boot pose
remains without deformation. Videos cover the full clip and highlighted step
at normal/half speed. Media integrity is checked by decoding every frame;
continuous realtime playback and subframe behavior were not reviewed.

| Stage | Decision | Evidence / reason |
| --- | --- | --- |
| Intent and rig preflight | needs_review | Existing character and unqualified binding reused. |
| Source action / visibility | needs_review | Source used for timing and visual comparison; hidden depth unresolved. |
| Skeleton / foot motion | rejected | Rigid controls retain floating/penetrating boots and asymmetric support. |
| Contacts / temporal behavior | rejected | Assumed-floor placement fails; actual contact timing and belt speed unknown. |
| Deformation / independent poses | needs_review | Boot shape changes measured; no new independent challenge-pose test. |
| Loop / ending | not_checked | Preserved clip; no loop or finish repair. |
| Export / engine | not_checked | Diagnostic arrays/videos only, no animation export. |

Technical audit complete; current animation remains unapproved for delivery.
The user's preference for improved arms is not acceptance of the feet or full
motion. The original candidate bytes are unchanged. No solver default changed.

## Consequence for multipose work

The inherited pose-aware weight compression addresses binding fidelity. It does
not impose foot support or recover ankle trajectories. The experimental 17-pose
memory bank was not consumed by this walk, and this audit does not test whether
it would help. Static examples alone do not establish temporal contacts.

The next motion trial should couple ankle placement and foot orientation with
source-derived support/swing phases, fixed limb lengths and pelvis reachability.
Use sole surface points for the floor constraint, allow heel/toe roll, and define
an in-place belt model before claiming reduced sliding. Preserve the improved
upper-body motion where feasible and report any necessary pelvis changes.
Evaluate stance, swing and transition poses separately before revisiting binding.

Reproduce with `.venv/bin/python experiments/salvage_walk_feet_diagnosis.py`, then
`experiments/review_salvage_walk_feet_diagnosis.py` and
`experiments/audit_salvage_walk_feet_diagnosis.py`. The primary audit refuses to
overwrite completed results; preserve them before a fresh run.
