# Dog jump: side versus elevated three-quarter source camera

2026-09-19. Completed a bounded camera comparison in support of the active failed
AI turning hop. No default promotion or new game export. Prior rejections remain.

## Controlled question

Can a different fixed source view improve ActionMesh recovery when geometry and
motion are identical? The source is the saved selected SkinTokens hurdle-jump
evaluation, remapped to the original textured dog. It retains the documented
skeletal fit limitations. Both inputs add the same known 150-degree turn, with
smoothstep timing from 2.4 to 3.5 seconds. This constructed turning jump is not
the exact failed AI video and does not certify physical contacts or travel.

Both inputs have the same 31 mesh poses at 6fps, material, lighting, orthographic
scale and frame times. The side camera direction is `(1,0,.18)`; the three-quarter
camera direction is `(1,-.7,.35)`. Azimuth and elevation change together. Neither
camera follows the actor. Exact render alpha avoids segmentation uncertainty;
there is no per-frame centering or rescaling. Upstream preprocessing uses one
shared crop across all 62 images. Full silhouettes were checked before dispatch.

Two independent view-specific Stage0 anchors are necessary because opening
images differ. Each full sequence uses seed44, the same cached weights, StageI
stride15 and StageII stride8. No clean-pose anchor insertion or downstream repair
is included. Thus the measured effect includes camera-induced changes to the
initial reconstruction; it is not an isolated visibility or temporal-stage test.

Only rendered pixels and inference settings are uploaded. Exact vertices,
source rig, turn schedule and cameras stay local. One GPU session runs two
anchors, two full motion predictions and two decodes, with a 2100-second worker
cap. No quality sweep. SkinTokens remains the eventual delivery rig; no new
rigging, fitting, skinning, AI-video generation or TypeSafe API call is needed.

## Input review and visibility

Codex inspected all 62 native inputs in four ordered sheets. Both cameras show
the crouch, extension and turn; front-on overlap occurs at different timestamps.
The three-quarter view does not keep all four paws visible throughout the turn.

A separate local ray test measures visibility of up to64 fixed triangle-center
samples in each low-paw region. It includes samples facing away from the camera,
so this is surface-sample coverage, not projected image area or model attention.
Approximate regions reuse the prior known-control bounds.

| Paw patch | Mean visible samples, side | Mean visible samples, three-quarter |
| --- | ---: | ---: |
| Front left | 45.21% | 42.54% |
| Front right | 33.01% | 48.79% |
| Hind left | 39.92% | 40.27% |
| Hind right | 33.82% | 33.01% |

The gain is concentrated in one front paw. It is not evidence that the motion
model uses that information successfully. `input-paw-visibility.json` retains
per-frame counts, exact sample IDs and tolerance.

## Evaluation contract

Each generated opening mesh gets one initial similarity registration to the
known opening, initialized from the camera orientation difference. No later
rotation or scale correction is allowed. Registration p95 above10% of opening
height withholds that case's absolute pose comparison. Initial shape mismatch
is reported independently from subsequent motion errors.

Measure per-frame edge-strain tails and collapsed triangles relative to each
recovery's own opening mesh; separately retain known-input strain. Compare
centered surface sets against truth (translation removal only), torso rotation
against the known animated torso, and local paw displacement after torso motion
removal. Paw correspondence is inferred from opening geometry and remains
approximate; local motion scores cannot waive heading failure. A stationary
model that ignores the turn fails even if its mesh stays intact.

Save each decoder window and verify first-write assembly against final outputs.
Review every native pose from shared opposing and quarter output cameras.
Source-camera changes must not become different output review angles that hide
deformation. Full source/recovery previews explicitly label the inputs as known
renders, not new AI videos, and outputs as raw generated meshes without new rigs.

## Artifacts and current decision

All files are in `experiments/out/dog_camera_angle/`. The local protocol freezes
source files and input images. A separate GPU protocol contains no truth. The
input review is hash-bound and does not attribute acceptance to the user.

Both candidates are rejected for usable motion. Integrity checks passed; neither
source angle resolves the turning-jump failure.
Contact, skeletal transfer, engine parity, rendered engine playback and held-out
generalization remain untested. Numeric integrity checks do not approve motion.


## Results and decision

| Own-opening deformation metric | Side input | Elevated three-quarter input |
| --- | ---: | ---: |
| Mean fraction of edges longer than twice their opening length | 1.62% | 4.45% |
| Worst-frame fraction | 4.01% | 10.81% |
| Worst p95 absolute log edge strain | 0.986 | 1.400 |

These are mesh-edge counts, not surface-area percentages or literal tears.
Both runs use their own generated opening topology. The quarter view increases
one front paw's mean visible sample fraction from 33.01% to 48.79%, but does not
improve overall recovery. That paw's exploratory body-relative displacement
score improves while other paws regress; correspondence remains approximate.

Codex reviewed all 31 native poses under three shared review cameras in twelve
ordered sheets, plus full-size source/recovery composites at frames 0, 17 and 30.
Both recoveries roughly follow early crouch/extension. Around frames 16–18 the
quarter recovery forms a broad stretched underside; later its body and limbs
remain distorted. The side result retains more recognizable shape but largely
misses the known turn and ends facing the wrong direction. Neither recreates the
known landing stance. This is ordered-frame inspection, not an engine playback
or user acceptance claim. Previews run at native 6fps without interpolation.

## Opening alignment discrepancy

The preregistered camera-derived alignment passes for the side opening (p95
4.21% of height) but fails for quarter (23.70%). The primary quarter absolute
pose scores remain withheld in `measurements.json`. Raw opening inspection
shows an upright quarter mesh whose nose points along -X; truth points along -Y.
The apparent initial tilt in the first comparison was an evaluator alignment
artifact and must not be attributed to ActionMesh deformation.

One posthoc +90-degree upright yaw initialization, selected from the opening
alone, brings quarter opening registration to 9.17%, below the unchanged 10%
gate. The same fitted similarity is applied across all frames. No later pose
correction, mesh repair or GPU inference occurs. Primary failure files remain;
`measurements-opening-axis-diagnostic.json` and the final preview explicitly
label this diagnostic. Quarter absolute pose comparisons remain exploratory.
Own-rest strain scores are exactly unchanged by this correction.

The final torso rigid-fit rotation magnitudes are roughly 13 degrees (side)
and 112 degrees (quarter), against about 150 degrees in the reference. The
quarter value does not mean 112 degrees of correct yaw: its final rotation error
is about 98 degrees, and nonrigid torso residuals make heading proxies unreliable.
P95 torso residual reaches 19.2% of height for side and 40.2% for quarter over the
clip. `torso-rigidity-diagnostic.json` preserves this limitation. The synthetic
similarity evaluator control passes to 4.65e-15; this checks coordinate math,
not uniqueness of registration between different generated shapes.

## Execution and workflow learning

One A100 session lasted 803.62 seconds, with two Stage0 anchors, two full StageI
sequence predictions and two StageII decodes. No inference retries. All 111
retrieved artifact hashes and 73 frozen source/input hashes pass; decoder window
assembly matches saved outputs. Four MP4s fully decode and retain 31 frames at
6fps; four GIFs retain 31 frames. GPU status is verified EXITED.

The controlled result supports treating viewpoint as a measurable input factor,
not a sufficient fix for this failure. Better visibility of one paw does not
ensure stable temporal geometry or correct body rotation. Do not infer a
reconstruction's world orientation from the input camera alone: validate opening
alignment separately, retain failures, and distinguish constant coordinate
alignment from per-frame motion correction.

This is one seed, two bundled azimuth/elevation settings, independent image-driven
opening shapes, clean known alpha, and a constructed turning jump. It does not
establish the best camera angle for arbitrary AI video. No shared model defaults,
new SkinTokens fit, game export or prior rejection changed. SkinTokens remains
the final-delivery rig. Further work needs a new bounded hypothesis about motion
recovery; repeated angle guessing is not supported by this result.

Main comparison: `input-and-recovery.mp4` / `.gif`. Three common output-camera
comparisons, full arrays, primary failed alignment and corrected diagnostic,
validation, visual review and hash-bound workflow record are retained beside it.
