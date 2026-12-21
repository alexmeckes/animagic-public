# Video-conditioned authored motion (experimental)

`animagic authored-motion` turns an explicit action recipe into a continuous
skeletal sequence, optionally fits its bounded parameters to reviewed video
observations, and writes NPZ and BVH candidates. This extracts the successful
jump construction from character-specific experiment code into a reusable local
runner. It reuses an existing rig; it does not run SkinTokens or GPU inference.

The first recipe reproduces the corrected Salvage turning jump. It is calibrated
to that pinned character and action, not a general humanoid default. New recipes
can reuse the channel/rotation/IK machinery without copying a solver script.
Automatic action recognition, recipe creation and anatomical mapping are absent.

## Run the saved jump

From the repository root, with the saved rig and video experiment present:

```sh
.venv/bin/animagic authored-motion profiles/authored/salvage-jump.json /tmp/jump-seed
.venv/bin/animagic authored-motion profiles/authored/salvage-jump.json /tmp/jump-fit --fit
```

Use a new output directory for each explicit trial. Existing directories are not
overwritten. Inputs are hash-verified before creating outputs, and video FPS,
frame count and native resolution must match the recipe/camera. The stored
48 fit observations and 22 reserved observations are reused for this integration
test. Those repeatedly inspected reserved frames are development regressions,
not fresh validation data or measured 3D ground truth.

Outputs include `seed.npz`, `seed.bvh`, optional `candidate.npz` and
`candidate.bvh`, a per-candidate `report.json`, and the existing hash-bound
`workflow.json` / `summary.json`. Numeric success never sets an approved export.
The BVH can enter the existing Blender `animagic apply-bvh` path; that subsequent
mesh export, native interpolation and engine playback still require their own
checks. This command does not bake a Blender scene or launch a renderer.

## Recipe contract

- **Character:** exact rig hash, named bone correspondence, explicit Z-up identity
  armature coordinates and rigging provenance. Lengths use the pinned armature's
  units. Other proportions/axes require a reviewed new recipe; no index guessing.
- **Motion:** parameter defaults/bounds and continuous channels. Channels support
  constants, shape-preserving keyframe curves, smooth turns, sine pulses, sums
  and explicit windows. Times are source frame coordinates, including fractions;
  a curve holds its endpoint outside its own interval.
- **Orientation:** ordered axis rotations in degrees composed with actor heading.
  Two-bone IK aligns heading-rotated rest segments, preserving axial orientation.
  Descendants without an explicit rotation inherit their parent's delta rotation.
- **Support:** explicit two-bone chains, bend poles and end lift channels. The
  current chain primitive holds the end's rest horizontal offset in the heading
  frame; changing heading rotates that target. A recipe must keep heading fixed
  during intended planted support. It does not implement arbitrary hand/body
  contact trajectories. The numerical reach margin is up to 1e-6 armature units.
- **Evidence:** pinned video, camera and manual observations in native pixels.
  Each observation declares its point, frame, uncertainty radius, split and
  provenance. Point regions are explicit vertex IDs on the hashed rig. Missing
  observations stay missing; averaged surface anchors are approximate proxies,
  not a visibility-aware anatomical detector.
- **Uncertainty:** authored phase/hidden-side assumptions and remaining unknowns
  are required fields. Camera calibration is supplied, not fitted.

The runner first compiles the seed and tests full-surface heading consistency at
three additional headings and 13 sampled phases. A failure stops fitting. The
fit uses only fit rows, parameter priors and target reach residuals, within a
fixed evaluation budget. Saturated bounds are reported, not expanded. Reserved
coordinates do not influence optimization or termination.

Each candidate reports source mean/worst errors with row-level detail, bone
length error, unreachable targets, whole-mesh floor penetration and edge
stretching. Mesh checks sample the **continuous recipe at half frames**. They
are not checks of Blender's separately interpolated bake. Contact schedules,
self-intersections, visual/action quality and engine playback are explicitly
unchecked; this runner cannot approve a delivery on its own.

## Gaps and next priorities

| Weak point | Current handling | Still needed |
| --- | --- | --- |
| One-off motion construction | Shared recipe/compiler, bounded fitter and BVH output | More independently reviewed action recipes; automatic selection/construction |
| Video interpretation | Pinned reviewed phases, points and camera; reserved-frame isolation | Candidate observations and phase estimates with confidence and occlusion handling |
| Hidden limbs and axial orientation | Explicit priors; full-surface heading control | Independent 3D controls, visibility-aware evidence and stronger depth constraints |
| Fitting sacrifices physical quality | Separate floor/stretch diagnostics and no automatic acceptance | Actual surface support/clearance constraints that preserve known feasible actions |
| Native interpolation and skin defects | Existing bake/mesh review remains required | Integration of delivered-subframe checks and rig qualification into this route |

The next substantive inference improvement is to produce reviewable source
observations and phase estimates for this explicit interface. The next fitting
improvement is surface support and clearance, tested on a known feasible action
before the saved jump/fall. Neither should be justified by image error alone.

[Integration evidence](reviews/salvage-authored-workflow.md).


## Observation assistance now available

The optional [video observation preparation](video-observation-preparation.md)
stage tracks sparse reviewed points, exposes gaps, and exports only explicitly
admitted observations to this fitter's schema. The [saved jump trial](reviews/salvage-observation-preparation.md)
replaced12 of48 fit point placements with reviewed flow while preserving reserved
source error. Its automatic phase estimates failed, and hands still needed manual
fallback. Recipe construction, phase review and hidden-side motion remain manual.
