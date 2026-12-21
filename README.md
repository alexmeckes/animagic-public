# Animagic

This is a public snapshot of an experimental project. The code, review notes, and selected previews are included. Some reports reference experiment outputs or GPU workspaces that are not part of this snapshot. Paths such as `/path/to/animagic` are placeholders.

Animagic explores turning a character mesh and an animation request into a reusable animated asset.
The practical delivery workflow includes **[agent-assisted finishing](docs/agent-assisted-finishing.md)**:
automated recovery and fitting produce a candidate, the agent corrects remaining
local motion issues on the existing rig, and the actual export is checked in the
game engine. Fully automatic recovery is not required for a useful assisted result.

There are now **two development paths**, with shared rig and output qualification:

| Path | Intended use | Current implementation |
| --- | --- | --- |
| **Standard-action retargeting** | Reusable humanoid idle/walk/run/jump suites from complete 3D motions | Local `retarget-run` transfers a supplied periodic action using explicit skeleton mappings. One Salvage run tested; a fully automated suite is not yet implemented. |
| **Video-driven reconstruction** | AI-video-to-animation, including game action suites and novel actions | Human/humanoid: endorsed SAM-Body4D → character transfer on Salvage. Nonhuman: experimental ActionMesh → original mesh → selected rig, exercised on the boar. Both remain agent-operated with contact limitations. Older `concept` routes remain available. |

The [current locked workflow](docs/locked-animation-workflow.md) fixes the
route decision, stage order and evidence required for a skeletal game asset.
It does not claim a universal recovery model or an unattended animal solver.
Git tracks the implementation, profiles and review records. Generated
`experiments/out/`, `runs/` and `assets/gen/` artifacts stay local and ignored;
links into those directories in review records require the saved workspace.

The [fresh boar walk](docs/reviews/boar-walk-repeatability.md) is the current
nonhuman reference: one AI video and one ActionMesh recovery were transferred to
the original textured mesh, fitted to its 28-bone SkinTokens rig, and played back
as a skeletal GLB in Godot. Hoof contact remains unqualified. The
[animal case runner](docs/animal-workflow-runner.md) records and resumes declared
stages without rerunning saved GPU work; it is not yet a generalized animal
solver. A [configurable SkinTokens joint-fit stage](docs/animal-skin-fit.md)
reproduces the saved boar fit exactly, but has not been tested on a fresh
animal; a [saved dog regression](docs/reviews/dog-reusable-animal-fit-regression.md)
also runs without solver changes but misses its surface-fidelity gate. The
[evaluation plan](docs/reviews/animal-workflow-evaluation-plan.md)
defines the next controlled comparisons and first-pass tests on new animals.
The [ActionMesh mesh-input A/B](docs/reviews/boar-actionmesh-mesh-input-ab.md)
improved source-view alignment and yielded another engine-verified skeletal
candidate, but its raw hoof deformation and contact remain unresolved; it is
not the selected game loop. Watch the [AI source beside both actual Godot rig
exports](docs/media/boar-source-vs-rig-ab.mp4) and the [selected loop replayed
three times in Godot](docs/media/boar-game-loop-godot.mp4).

**Recommended humanoid AI-video path (user-endorsed 2026-09-15):
[human-first video to game animation](docs/human-first-game-animation.md).**
Generate and review a human action video, recover it with SAM-Body4D, inspect the human
in two views, transfer to the existing character rig, then qualify smoothing, loops and
actual game-engine playback. The smoothed Salvage walk/run/jump/use suite is the saved
reference. Foot/prop contact and some crossings remain unresolved; this is a useful
workflow, not a claim of unattended production readiness. No new SkinTokens inference
was needed for that suite. The [motion-first direction](docs/motion-first-direction.md)
retains the decision history and direct retargeting remains a complementary control.

The [direct Salvage run](docs/salvage-direct-run.md) produced a substantially clearer running action.
It used a character-specific 23-bone rig, fresh Blender skinning, and a saved complete 3D run.
**That experiment did not use SkinTokens or the remote GPU pipeline.** Rig deformation and temporal
checks still fail, so it remains a diagnostic candidate. SkinTokens remains available in the existing
preparation path; a successful rigging call is not rig qualification.

The experimental [MoCapAnything pipeline route](docs/mocapanything-pipeline.md)
now connects corrected float32 video inference, saved joint predictions and
selectable geometric/learned rotation decoding to `concept --motion mocapanything`.
It reuses prepared rigs (including SkinTokens), preserves fractional timing and
checks diagnostic exports through the shared review gates. Decoder/export retries
reuse verified inference outputs. Local GPU integration reproduces the saved
Salvage experiment; its animation quality remains unapproved.

The experimental [authored-motion runner](docs/authored-motion.md) provides a local
alternative within video-driven work: a reviewed action recipe → continuous motion
→ bounded video-point fit → diagnostic NPZ/BVH. It reproduces the corrected Salvage
jump using the existing SkinTokens rig, without a new GPU job. Recipe construction,
source observations and camera setup remain manual; image improvement does not
approve contact, deformation or playback quality.

An optional [observation-preparation stage](docs/video-observation-preparation.md)
now proposes video landmark tracks from sparse reviewed seeds and flags missing
spans. Explicitly reviewed points can enter the authored fitter. The jump trial
replaced12 of48 manual point placements; automatic phase estimates still failed.

Read [the two workflow paths and automation roadmap](docs/workflow-paths.md) for the architecture,
implemented commands, manual setup, and next milestone. Follow the shared
[animation workflow](docs/animation-workflow.md) and keep an
[animation review record](docs/templates/animation-review.md) for each candidate. A convincing preview,
a technical pass, and production acceptance are separate pieces of evidence.

This README's detailed video stages and original benchmark history describe the older reconstruction
runner. They do not describe the recommended SAM-Body4D workflow or the direct-retargeting experiment.
Use the [current workflow contract](docs/locked-animation-workflow.md) to choose
the route by anatomy and the [human-first runbook](docs/human-first-game-animation.md)
for the saved Salvage path.

Contents

1. [The pipeline at a glance](#1-the-pipeline-at-a-glance)
2. [How each stage works](#2-how-each-stage-works)
3. [Running it](#3-running-it)
4. [Settings and CLI reference](#4-settings-and-cli-reference)
5. [Run folder layout](#5-run-folder-layout)
6. [Validating against ground truth](#6-validating-against-ground-truth)
7. [The process: experiment log](#7-the-process-experiment-log)
8. [What we learned](#8-what-we-learned)
9. [Known limits and next steps](#9-known-limits-and-next-steps)
10. [Costs, assets, status](#10-costs-assets-status)

---

## 1. The pipeline at a glance

For standard actions, the intended path is:

```text
mesh → rig setup and qualification (once per character)
     → choose complete 3D action → direct retarget → adapt contacts/proportions
     → deformation + loop + export + engine review → accepted animation
```

Only explicit saved-action retargeting and the reusable checks are implemented here. Automatic action
selection, general rig calibration, contact adaptation, and suite orchestration remain future work.
`retarget-run` currently writes diagnostic motion NPZ/BVH; export/review are separate stages.
See [direct-path usage and input requirements](docs/workflow-paths.md#using-the-direct-path-today).

The diagram below shows the existing **video-driven reconstruction** execution path. The working review sequence is
**rig → source/visibility → motion → skeleton/contacts → deformation → loop/ending → engine**.
The runner does not yet automate every review in that sequence; unattended output remains a candidate
until the missing evidence is recorded.

```
mesh.glb ──► prepare (once per character)
              decimate → rig (SkinTokens on the GPU, or keep the asset's own rig) → rig_data.npz
              → turnaround renders from saved cameras: natural look AND a tracking-friendly look
                (every limb its own hue, mirrored limbs complementary, surface-locked noise) → projections
              → rig qualification: independent limb poses, distal weights and deformation (local)
                                        │
concept text ──► video  (Omni or H3 via fal)  first frame = the tracking-textured render, locked camera, plain bg
                    │                          locomotion concepts use the elevated side camera (30° above)
                    ▼
                 track  (CoTracker3 on the GPU)
                    seed only on vertices clear of other limbs → track → re-track in a stabilized crop that
                    follows the character → colour filter (a track on grey or on another part's hue is dropped)
                    → re-seed parts hidden in frame 0 → drop far-limb tracks that duplicate the near limb
                    ▼
                 ik  (local, torch)
                    bone rotations + root translation that reproject onto the tracks; two passes
                    (outlier weights + learned hinge axes); all clips of a concept solved as one sequence
                    ▼
                 clean-up (local)
                    planted feet → belt speed → root motion; foot-lock re-solve pins planted feet
                    ▼
                 skeletal (Blender)  apply BVH → animated.glb + baked vertices + preview (camera follows the root)
                    ▼
                 route  reprojection error ≤ 2% of the character's height?
                    ├── yes ──► export skeletal GLB + BVH (+ preview.mp4)
                    └── no  ──► recon (R-DMesh, GPU) 4D mesh ──► Alembic vertex cache + morph-target GLB
```

Original tracker-route rationale (historical): the video's first frame is our own render,
so the camera is known exactly and every pixel of the character maps to a known mesh vertex. A point tracker
then measures where those points went at full resolution and full frame rate, and a skeleton is solved to match.
The learned video-to-4D model (R-DMesh) keeps only 17% of the motion amplitude on the same clips and is kept for
the non-articulated tier and as an optional depth prior.

Current accuracy on the Khronos fox's own animation cycles (rendered, tracked and solved exactly like a
generated clip, then compared with the true bone rotations and vertices; error in % of the bounding-box
diagonal, phase = left/right alternation of the feet, -1 is a perfect trot):

| clip | vertex error | legs | left/right phase (truth) | perfect-track floor |
|---|---|---|---|---|
| Walk (trot) | 2.2% | 2.4% | -0.88 (-0.86) | 2.0% |
| Run (bounding gallop) | 4.4% | 5.4% | +0.57 (+0.52) | 3.6% |

The floor is what the same solver reaches when handed the exactly right 2D positions, so on Walk the tracking is
no longer the limit. On a real Omni clip of the fox the far legs come out at 83-92% of the near legs' swing with
clean alternation (-0.97 / -0.94), and the character walks forward with planted feet.

---

## 2. How each stage works

### 2.1 prepare: rig, cameras, renders (`animagic prepare <name> <mesh.glb>`)

1. **source**: the mesh is copied to `runs/<name>/source.glb` and decimated to `max_verts` (8000) if larger.
2. **rig**: SkinTokens / TokenRig on the pod produces a skeleton and skin weights (`rigged.glb`). `--keep-rig`
   keeps an asset's own rig and strips its animations (no GPU); `--use-skeleton` lets SkinTokens re-skin an
   existing skeleton.
3. **rig_data**: `blender/export_rig_data.py` writes `rig_data.npz`: rest vertices (world and armature space),
   faces, normalized weights, bone heads/tails/rest rotations/parents, armature matrix, bone names.
4. **turnaround**: `blender/turnaround.py` detects which way the character faces (principal-axis heuristic,
   `--front +x` to override), then for each view (front, three-quarter, side, side_high, back) fits a camera so
   the whole mesh is in frame with a lens shift (validated against Blender's own projection to 0.0002 px, in
   landscape and portrait), renders the natural look, and renders the **tracking look** (section 2.3) as
   `<view>_tracking.png`. It saves `cameras.json` (every camera's matrix, lens, sensor fit, shift, resolution,
   plus the facing vector) and `tracking_colours.json` (the hue of every bone).
5. **projection**: `blender/project_vertices.py` projects every vertex through a saved camera and records which
   are visible (`projection_<view>.npz`); other views are projected on demand.

### 2.2 video: concept to clip (`animagic/stages/video.py`, `chain.py`)

The concept text goes to a video model through fal.ai: Gemini Omni Flash 1.1 (`omni`, 1280x720, 24 fps) or
MiniMax H3 / H3 Max (`h3`, `h3max`, 1344x768). The request is image-to-video with the character's render as the
first frame (`start_mode = first_frame`), so frame 0 of the clip *is* our render and every track starts on a
known vertex. The prompt adds a camera clause (locked-off tripod, no pan, no zoom, character centred, plain light
grey background, motion starts immediately). The view is chosen per concept (`choose_view`): concepts with a
locomotion word (walk, run, trot, gallop, ...) use `locomotion_view` (default `side_high`, the side view from 30
degrees above), everything else the three-quarter view.

`--beat` splits a concept into several clips; clip k is seeded with clip k-1's last frame, its tracks continue
from the points still visible there, and the clips are concatenated with the duplicated boundary frame dropped.

Which render is sent matters: with `track_texture` (default on) the model gets the tracking-textured render, and
the video comes out looking like a rainbow fox. That is fine: the video is a motion source, never a deliverable,
and the exported GLB still carries the asset's own materials. Both Omni and H3 keep the colours through a whole
clip. `ANIMAGIC_TRACK_TEXTURE=0` sends the natural render (run folders then lose their `--tex` suffix).

### 2.3 the tracking texture (`blender/_common.py: apply_tracking_material`)

Every vertex takes the flat colour of its dominant vertex group (bone). Hues are assigned in golden-ratio steps
so neighbouring bones differ, and **mirror-image bones get complementary hues**: pairs are found by name
(Left/Right, `.L`/`.R`, `_l`/`_r` tokens; `rig.mirror_pairs`) and, for bones without a side in their name, by
reflecting the skeleton across its symmetry plane and taking mutual nearest neighbours. The colour is multiplied
by a high-frequency noise in Blender's *Generated* coordinates, which are computed on the undeformed mesh, so the
pattern sticks to the surface while the character moves. Shading is kept (a lit Principled BSDF): an unlit version
tracked worse. Alternative patterns are available for tests (`tracking_cells`, `tracking_unlit`) and did not beat
the noise.

Why it works: CoTracker locks onto local appearance. A flat-shaded low-poly leg has none, so the tracker loses
the legs whenever they cross and jumps between left and right legs. With the texture, leg-track visibility
doubled (32% to 60% of frames on Walk) and jumps fell 3x, and the colours let later stages verify a track is
still on its own part.

### 2.4 track: 2D tracks of known vertices (`animagic/stages/track.py`, `remote/runpod_track.py`)

CoTracker3 (offline model) runs on the pod. Facts that shaped this stage:

- CoTracker3 resizes every clip to 512x384 internally. Feeding it a larger video changes nothing (measured), so
  a character filling half the frame is tracked at about 170 px tall. The fix is a **stabilized crop**
  (`track_crop`): after a first full-frame pass, a window sized to the character's extent plus a margin follows
  the character (smoothed centre per frame, free aspect because the model squashes any input to 4:3 anyway), the
  clip is re-tracked inside it, and the tracks are mapped back. At real-clip framing this is a 2.4-2.9x
  magnification and cut track jumps 3x.
- **Safe seeding** (`seed_margin`, 1.2% of the character's pixel height): a query point must not lie within the
  margin of a visible vertex of a non-adjacent bone (that is exactly where a tracker patch straddles the near
  and the far leg), and must not be an isolated sliver. The same rule filters re-seeded points.
- **Colour filter** (`track_colour_filter`): for every visible track-frame the video pixel (3x3 median) is
  compared with the bone's palette hue; grey pixels (background, saturation < 0.22) and pixels closer to another
  hue (tolerance 0.09 of the hue circle) mark the track invisible on that frame. On real clips this removes
  15-25% of "visible" track-frames, most of them tracks that had wandered onto the background.
- **Re-seeding** (`track_reseed_rounds`): after round 0 a provisional IK poses the character, Blender projects
  the posed mesh every 24 frames, and vertices that became visible later (a leg that was hidden in frame 0) get
  their own queries, tracked forward and backward from that frame.
- **Duplicate rejection** (`track_dedupe`): two tracks of non-adjacent bones that share a trajectory for 6+
  frames are one limb seen twice; the farther one (rest-pose camera depth) is dropped on those frames.

Tracks are stored in render pixels (`tracks.npz`: tracks (T,N,2), visibility (T,N), vert_idx, t0, fps), with the
video-to-render scale handled inside the stage (H3 returns 1344x768 for a 1280x720 seed).

### 2.5 ik: skeleton from tracks (`animagic/stages/ik.py: solve_ik_views`)

Unknowns: a local axis-angle rotation per bone per frame and a root translation per frame. Forward kinematics
and linear blend skinning (top-4 weights) give every tracked vertex's world position, a pinhole camera projects
it, and Adam minimizes:

- **reprojection**: Huber loss (4 px) between projected vertices and tracks, weighted by visibility (invisible
  points keep a 0.3 floor weight) and per-point weights;
- **smoothness**: second differences of rotations and root (acceleration), so a gait cycle is not damped away;
- **rest prior** (weak), **no-twist** about each bone's own axis, **floor** (no vertex below the rest-pose floor),
  **small depth change** of the root along the camera axis;
- optional **3D prior** (`--prior rdmesh`): pull toward an R-DMesh reconstruction anchored to the rest pose;
- optional **foot contacts**, **silhouette** (pytorch3d, GPU only), **anchors** (used by the clean-up),
  **hinge axes**.

Two passes (`two_pass`): the first solve yields per-point residuals, from which points a skeleton cannot explain
are down-weighted (IRLS; `pass2_weights` global or part-relative) and each bone's dominant rotation axis is
learned (PCA of its local rotation vectors); the second solve adds a hinge penalty for rotation off that axis.
Several clips of one concept are solved as **one sequence** (each clip's tracks are a view over its own frame
range), so smoothness spans the cuts, and the motion is eased over +-10 frames around each seam.

Multi-view: the same solver accepts several views with their own cameras and frame maps (used by the
ground-truth two-view tests and the split-screen experiment); a learned orbit correction exists for approximately
known cameras.

### 2.6 clean-up: root motion and foot lock (`animagic/stages/cleanup.py`)

A locked camera keeps the character centred, so video models make it walk on a treadmill: the body never moves
and the planted paws slide backward. Reproduced faithfully, that is a moonwalk. The clean-up does what every
mocap pipeline does after a solve:

1. foot groups = the rest-pose vertices near the floor, one group per bone; their centroid and lowest point are
   tracked through the solved motion;
2. **stance** = the foot's lowest point within 4% of the character height of the lowest level it reaches, for 3+
   frames, *and* not moving forward along the facing direction (on a treadmill the planted feet go backward, the
   swinging ones forward at the same height);
3. **belt velocity** = minus the median velocity of the planted feet, interpolated over frames with no planted
   foot, smoothed, zeroed below 0.1% of the diagonal per frame (a standing character must not drift), and
   integrated into a root offset;
4. **foot lock** (`cleanup = lock`): a warm-started re-solve (120 iterations, an anchor term at weight 200) makes
   each planted foot's centroid follow the belt exactly in the camera frame, so after the root offset is added
   the foot stands still in the world.

Measured on real clips: planted-paw slide 0.5-0.7% of the diagonal per frame before, 0.03-0.05% after; the fox
travels 1-2.3 diagonals over a trot instead of 0.03. Previews follow the root so the character stays in frame.

### 2.7 skeletal export and preview (`blender/apply_bvh.py`)

The BVH is applied to the rigged asset with a world-space delta retarget (each bone's solved world rotation
relative to its rest, so the rig's own bone rolls do not matter), keyframed, baked to vertices (`bake.npz`, used
by the router and the analyses), exported as an animated GLB, and rendered from the saved camera of the video's
view. With clean-up on, the preview camera travels with the root.

### 2.8 route and the vertex-cache tier

Tracking path: if the solved skeleton reprojects onto the tracks within `route_reproj_threshold` (2% of the
character's pixel height, median over tracked points, measured on the *unweighted* first pass so pass 2 cannot
hide what a skeleton cannot explain), the concept is articulated and the skeletal export is selected for final quality inspection. Otherwise the
R-DMesh path runs: the clip is resampled to 64 frames, R-DMesh (rectification off) reconstructs a 4D mesh on the
rig's own topology, the mesh is anchored to the rest pose on frame 0 (reconstruction drift is constant over a
clip), and it is exported as an Alembic cache plus a morph-target GLB. On the `--motion rdmesh` path the router
uses per-part rigidity instead (95th percentile over frames against `route_threshold` 0.03).

---

## 3. Running it

### Quick start (no keys, no GPU)

```bash
/opt/homebrew/bin/python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/animagic doctor
.venv/bin/animagic selftest            # synthetic creature, two concepts with mock stages (~10 s)
.venv/bin/animagic selftest --preview  # same, plus MP4 previews rendered in Blender
.venv/bin/python -m pytest -q
```

Needs Blender 5.x (default `/Applications/Blender.app`, override with `ANIMAGIC_BLENDER_BIN`) and ffmpeg.

### Real run

1. `cp .env.example .env`, set `FAL_KEY` (video) and `RUNPOD_API_KEY` (GPU stages), optionally `HF_TOKEN`.
   Set `ANIMAGIC_BACKEND=runpod` and `ANIMAGIC_VIDEO_PROVIDER=omni` (or `h3`, `h3max`).
2. `animagic runpod up` creates one pod (A100 80GB, secure cloud, 100 GB `/workspace` volume), starts the agent
   and builds both environments on the pod. The first build takes 40-60 minutes and is resumable; later starts
   take seconds. `animagic runpod status`, `animagic runpod logs`, `animagic runpod exec "nvidia-smi"`.
3. `animagic prepare fox assets/fox.glb --keep-rig` (an already rigged asset) or
   `animagic prepare dog assets/gen/dog.glb` (rig it with SkinTokens). Characters prepared before the tracking
   renders existed need `animagic prepare <name> <mesh> --redo turnaround` once.
4. `animagic concept fox "the fox trots forward, then stops and looks around"` (add `--provider omni`,
   `--prior rdmesh`, `--beat ... --beat ...`, `--view side`, `--from-stage ik`, `--force` as needed).
5. Results: `runs/fox/concepts/<slug>/summary.json`, `route.json`, `export/` (GLB, BVH, preview.mp4).
6. The vertex-cache fallback needs R-DMesh's 34 GB of weights: `ANIMAGIC_RDMESH_WEIGHTS=1 animagic runpod setup`.
7. `animagic runpod stop` when done (the volume persists, about $20/month at 100 GB; `runpod terminate --yes`
   deletes it). `ANIMAGIC_RUNPOD_AUTO_STOP=true` stops after every concept.

### The RunPod backend

For a cached pod whose original host has no free GPU, use the
[portable-cache recovery procedure](docs/reviews/runpod-portable-cache.md).
After migrating and verifying `/workspace`, configure
`ANIMAGIC_RUNPOD_NETWORK_VOLUME_ID` and opt in with
`ANIMAGIC_RUNPOD_REPLACE_UNAVAILABLE=true`. The launcher can then replace a
capacity-blocked stopped pod on the same network volume while retaining the old
pod. It verifies storage identity and refuses to repeat an uncertain creation
request. A network volume remains tied to its datacenter.

The pod's start command decodes a stdlib-only agent (`animagic/remote/runpod_agent.py`) from an environment
variable and serves it on port 8000, reachable at `https://<pod-id>-8000.proxy.runpod.net` with a per-pod token
(`.runpod_state.json`, git-ignored). The Mac uploads inputs in 6 MB chunks (the proxy cuts requests at 100 s),
starts jobs in the right venv (`/workspace/venvs/skintokens`: torch 2.7 + bpy; `/workspace/venvs/rdmesh`: torch
2.8 + pytorch3d + CoTracker + rembg), polls them, and downloads results. `runpod_setup.sh` builds everything in
phases and is idempotent. Modal remains available as an untested alternative backend.

The [SkinTokens startup adapter](docs/skintokens-startup.md) avoids importing the model
stack in the Blender file service and records startup/import timings. Enable it with
`ANIMAGIC_RUNPOD_LAZY_BPY_START=true` for the verified, pinned upstream version. File
uploads retry transient proxy failures with identical bytes; GPU job submissions are
never automatically replayed. Startup latency and inference latency are measured separately.

---

## 4. Settings and CLI reference

All settings are environment variables with the `ANIMAGIC_` prefix (or `.env`), read by `animagic/config.py`.

| setting | default | meaning |
|---|---|---|
| `backend` | mock | `runpod`, `modal` or `mock` for the GPU stages |
| `video_provider` | mock | `omni`, `h3`, `h3max`, `mock` |
| `clip_seconds` / `aspect` / `start_mode` | 8 / 16:9 / first_frame | clip length, aspect, seed with the render as first frame |
| `video_view` | auto | camera of the first frame; `auto` = `choose_view` |
| `locomotion_view` | side_high | camera for locomotion concepts (elevated side) |
| `track_texture` | true | seed the video model with the tracking-textured render |
| `track_max_points` / `track_max_width` | 2500 / 1280 | query budget, tracker input width |
| `track_crop` / `track_crop_margin` | true / 0.15 | stabilized crop re-track, margin as a fraction of the character's extent |
| `seed_margin` | 0.012 | no seeds within this fraction of the character height of another limb |
| `track_colour_filter` | true | drop track-frames on background or on another part's hue |
| `track_dedupe` | true | drop far-limb tracks that duplicate the near limb |
| `track_reseed_rounds` / `_every` / `_max` | 1 / 24 / 1500 | re-seeding of parts hidden in frame 0 |
| `ik_iters` | 300 | iterations per solve |
| `two_pass` / `hinge_weight` | true / 2.0 | outlier weights + learned hinge axes |
| `pass2_weights` / `pass2_reassign` | global / false | part-relative IRLS, jump-to-other-part rejection (measured neutral) |
| `motion_prior` / `prior_weight` | none / 8.0 | R-DMesh 3D prior in the IK |
| `contact_weight` | 0 | foot-contact term (measured ceiling ~0.2 points) |
| `cleanup` | lock | `none`, `root` (root motion only) or `lock` (+ foot lock) |
| `cut_smooth_frames` | 10 | easing around clip seams |
| `route_reproj_threshold` | 0.02 | skeletal if median reprojection ≤ 2% of the character height |
| `motion_source` | track | `track`, `rdmesh`, or explicit experimental `mocapanything` |
| `mocap_config` | none | runtime and conditioning JSON for the MoCapAnything route; see its guide |
| `recon_frames` / `route_threshold` / `fit_iters` | 64 / 0.03 / 3 | R-DMesh path |
| `max_verts` | 8000 | decimation target |
| `out_fps` / `preview` / `preview_size` | 24 / true / 512 | output |
| `reshoot`, `reshoot_angle`, `reshoot_ramp_frames`, `reshoot_side` | off | ReCamMaster second view (experimental, rejected) |
| `runpod_*` | | pod name, image, GPU types, cloud, volume, ports, auto start/stop |
| `runpod_lazy_bpy_start` | false | guarded lazy Blender service startup for the pinned SkinTokens source; see startup report |
| `render_width` / `render_height` | 1280 / 720 | turnaround resolution |

CLI: `doctor`, `selftest`, `prepare`, `concept`, `validate`, `status`, `turnaround`, `apply-bvh`,
`runpod {up,status,setup,stop,terminate,jobs,logs,exec}`, `modal-deploy`, `modal-prepare-weights`.
`animagic concept --help` lists the per-run overrides (`--provider`, `--view`, `--prior`, `--contacts`,
`--motion`, `--reshoot`, `--beat`, `--seed`, `--from-stage`, `--force`, `--no-preview`).

---

## 5. Run folder layout

```
runs/<character>/
  source.glb  manifest.json
  rig/rigged.glb  rig/rig_data.npz  rig/projection_<view>.npz
  rig/turnaround/{front,three_quarter,side,side_high,back}[_tracking].png  cameras.json  tracking_colours.json
  concepts/<slug>[--<view>][--tex]/
    video/clip_00.mp4 ... full.mp4               concept -> video (first frame = our render)
    track/clip_00/{r0,r0_crop,r1}/tracks.npz      tracker rounds; crop.npz; queries_r*.npz; merged tracks.npz
    recon/                                        R-DMesh (prior or vertex-cache path)
    ik/all_clips.bvh  ik/cleanup.bvh              solves (joint across clips; after foot lock)
    fit/anim.bvh                                  final motion (root motion applied, seams eased)
    skeletal/animated.glb  skeletal/bake.npz  skeletal/preview.mp4
    route.json  summary.json  manifest.json  logs/
    export/<slug>_skeletal.glb  <slug>.bvh  preview.mp4      (or animated.abc + morph-target GLB)
  validate/<action>[_<view>][_<texture>][_x<speed>][_z<zoom>][_<tag>]/   ground-truth runs (section 6)
```

Every stage is cached in `manifest.json`; `--from-stage <stage>` re-runs from a stage, `--force` everything.

---

## 6. Validating against ground truth

Production and validation share `stages/refine.py`: hinge axes learned from the first solve
remain fixed through refinement and cleanup. Fresh validation tracks use visibility in the
actual first animated frame. Source/prepared vertex correspondence checks rest positions and
skin weights, allowing seam splits without silently accepting changed geometry. Reseeding
projects posed vertex caches directly to preserve vertex IDs across Blender operations.
The [shared-path and biped evaluation](docs/shared-validation.md) records a failed gait case
despite accurate 2D tracking, with fitted and unseen-view comparisons.

An asset that ships with its own animation (the Khronos Fox has Survey, Walk, Run) can score the whole motion
path exactly: `animagic validate fox --action Walk` renders the clip from a saved camera exactly like a generated
clip, tracks it on the pod, solves, cleans up, and compares with the true bone rotations and vertices. It reports:

- tracker accuracy on the frame-0 points (median px, visible fraction, jump fraction, per bone),
- vertex error and rotation error overall and per bone, with and without clean-up,
- the perfect-track floor (the solver given the exactly right 2D positions),
- **gait structure**: left/right phase of every mirrored foot pair (correlation of their forward positions
  relative to the body) for the truth, the solve and the cleaned motion, and planted-foot slide before/after.

Variants: `--view side|side_high|three_quarter`, `--texture tracking|tracking_cells|tracking_unlit`,
`--speed 0.5`, `--zoom 0.6` (character at real-clip size), any `ANIMAGIC_*` setting. Renders and tracks are
reused (`--no-reuse` to redo), so solver variants take seconds; `--tag` keeps variants apart. The scripts in
`experiments/` drove the sweeps below.

---

## 7. The process: experiment log

Everything here was measured; each round ends with a decision. Errors are vertex errors in % of the fox's
bounding-box diagonal unless stated. "Real clip" means a generated fox clip, scored against its own tracks or
by gait structure since there is no truth.

### Round 0: the plan

Original idea: rig with SkinTokens, get poses from an image model, generate video with Omni or H3, extract the
motion from the video, apply it to the skeleton. Agreed changes before building: video-first ordering, two output
tiers with a router, no image-model poses (a rigged asset can be posed and rendered directly), all video through
fal with one client, GPUs on RunPod with a stdlib agent.

### Round 1: motion source (R-DMesh vs tracking)

First real clips through R-DMesh looked "like nothing". Audit on the fox Walk truth: the 4D mesh had 13.6% vertex
error, 47 degrees of bone error, and 17% of the motion amplitude; MoCapAnything was dropped for FBX-only input and
zero root translation. Tracking known vertices with CoTracker3 and solving the skeleton against the tracks gave
5.5% / 18 degrees with the full amplitude. **Decision: tracking + IK is the skeletal path; R-DMesh is the
non-articulated tier.** Router changed to per-part rigidity for the R-DMesh path and rest-pose anchoring added
(R-DMesh drifted parts by 12% on frame 0).

### Round 2: why the gait was missing

The Omni fox's gait was not captured while the rest of the motion was. Cause: occlusion, not depth. Leg tracks
were invisible for most frames and the solver's hard visibility mask let the legs collapse to rest. Soft
visibility (0.3 floor weight) and acceleration smoothing restored the cycles. Camera per concept: a side camera
for locomotion words (5.0% to 3.9% on Walk). Re-seeding hidden parts worked but gained nothing on Walk.

### Round 3: a second view

Two synchronized views (rendered) halve the error (5.0% to 2.6% with real tracks, 0.9% with perfect ones) and
the solver can refine an approximately known second camera as an orbit (yaw, arc scale, distance; elevation and
drift must stay frozen or the camera absorbs the pose). Getting a second view of a *generated* clip failed three
ways: ReCamMaster re-shoots re-posed the subject (the fox turned toward the new camera: 27.8% vs 5.1%; 30 degrees
still 12.7%); an H3 reference-video side clip was not frame-synced (it helped exactly as much with its frames
reversed: a generic prior, 5.1% to 3.9%); FreeOrbit4D was judged overkill. **Decision: single view, second view
stays experimental.**

### Round 4: R-DMesh levers and the depth prior

Sweep on the truth: rectification off (`--no_jump`) is the one lever that matters (13.6% to 5.4%); guidance adds
amplitude as noise; crop irrelevant. Used as a 3D prior inside the IK at weight 8: 5.0% to 3.3% on Walk. Foot
contacts: the detector works but the ceiling is tiny (5.04% to 4.82% with oracle contacts). **Decision: prior
optional (`--prior rdmesh`), contacts off.**

### Round 5: multi-beat seams

Two 8 s clips chained by first frame; the per-clip splice had a 4.8 degree single-frame jolt at the cut. Joint
solve across clips plus Gaussian easing: 0.1 to 1.6 degrees per frame over 15 frames. Duplicated boundary frame
dropped from the concat. **Decision: joint solve + easing, default.**

### Round 6: leg motion (solver side)

Two-pass solve (IRLS point weights + learned hinge axes): Walk 3.28% to 3.06%, rotation 20 to 16.6 degrees.
Silhouette term (pytorch3d soft mask on the GPU, IoU + distance-transform pull): reaches the right pixels in the
overlays, no vertex gain on Walk or Run. Run cycle added as a second truth: 9.4% three-quarter, 7.1% even with
perfect tracks, 6.7% from the side. 2x upscaled tracking: no gain. **Decision: two-pass default; silhouette
parked; fast gaits are view-limited.**

### Round 7: the fox with everything (H3, side, prior)

Real clip routed skeletal at 2.19 px median (was 2.95). Per part: body/head/tail/front legs 2-2.7 px, hind legs
9 px. Hind paws swung only 48% as far as in the video, front paws 89%. Leg tracks visible in only 35% of trot
frames. **Diagnosis: a tracking/occlusion problem, not smoothing.**

### Round 8: trackability

Tested on the truth from the side camera (Walk / Run): solver levers (part-relative weights, jump-to-other-part
rejection) neutral; slow motion 0.5x neutral; stabilized crop 3.5% / 6.7% at ground-truth framing, and at
real-clip framing 4.4% to 3.7% and 6.9% to 6.65% with jumps cut 3x; **tracking texture 2.8% / 5.2%** (baseline
3.9% / 6.6%), leg visibility 32% to 60%, at the perfect-track floor on Walk. Also found: CoTracker3 works at
512x384 internally. Real H3 clip with the textured seed: hind-leg residual 9.0 to 3.1 px, hind-paw swing 48% to
85%. **Decision: texture and crop on by default.**

### Round 9: gait structure (the hop)

The 2D fit was tight, the fox hopped: left/right phase +0.98 hind, +1.00 front. Measured causes: far-leg tracks
were exact copies of the near-leg tracks (captured at the silhouette); the video was a treadmill (body fixed at
645 px, paws sliding 5-9 px per frame, hind paws lifting 2-9 px of 329); the tracker saw paws only during stance;
and the first palette had given left and right legs near-identical hues. Fixes: safe seeding, complementary
palette + colour filter, duplicate rejection, elevated side camera, mocap clean-up. Truth (Walk / Run): 2.2% /
4.4%, phase -0.88 / +0.57 vs truth -0.86 / +0.52 (the Run cycle really is a bounding gallop), slide 3-6% to
0.05-0.13%. Fresh H3 clip: phase +0.98 to -0.91 hind, +1.00 to -0.61 front, slide 0.7% to 0.03%, travel 0.03 to
0.98 diagonals. **Decision: all five on by default; phase and slide reported by `validate`.**

### Round 10: what else reads better, and the source

Truth, Walk, elevated side: cell pattern 2.17% (noise 2.21%), unlit 2.71% and phase -0.58 (shading helps),
tighter framing 2.68% / -0.68, frontal three-quarter 4.25% (sees far limbs 30% vs 20% but foreshortening costs
more). **Texture readability is at its ceiling; the limit is far-limb visibility.** Same concept through Omni:
strides 2.5x longer (belt 0.33 vs 0.13 diagonals per second), paw lift 9-15% vs 3-8% of the height, and the
solve followed the fox's full turn to camera. **Decision: prefer Omni for locomotion.**

### Round 11: split-screen second view

Seed = elevated side on the left, front three-quarter from the other side on the right, with a divider. Omni kept
the layout (frame 0 mask IoU 0.92), each panel was tracked with its own exactly known camera, and the right panel
saw the hidden limbs (54% vs 23%). But the panels were not the same animation: a 3-frame lag (body-bob
cross-correlation, confirmed by a lag sweep), different leg timing, different actions at the end. Joint solve at
the best lag vs the left panel alone: left-view fit 2.0 to 3.3 px, far-leg swing 92%/83% to 83%/80%, phase
-0.97/-0.94 to -0.94/-0.84. **Decision: not adopted; single view stays.** Two bugs fixed on the way: the pinhole
camera for portrait frames (Blender's AUTO sensor fit spans the longer side with `sensor_width`; 69 px off) and
even-sized preview encoding.

---

## 8. What we learned

- **The video is a motion source, not a deliverable.** Paint the character for the tracker (limb hues,
  complementary mirrored limbs, surface-locked noise). This was the single biggest win and it costs nothing.
- **Score gait structure, not only reprojection.** A 2 px fit can hide a hopping fox. Left/right phase and
  planted-foot slide are now first-class metrics.
- **Occlusion beats depth ambiguity as the error source.** Far limbs from one camera are the remaining limit;
  everything on the solver side (weights, jump rejection, contacts, silhouette) was measured neutral once the
  tracks were good.
- **Know the tracker.** CoTracker3 works at 512x384; upscaling is useless, a following crop is not. Shading
  helps it, unlit colours hurt.
- **Video models make treadmills.** With a locked camera the body stays put and the feet slide. Mocap clean-up
  (root motion from the planted feet, foot lock) is a required stage, not a polish.
- **Camera per concept.** Side, elevated 30 degrees, for locomotion; three-quarter otherwise. Frontal views see
  more of the far legs but foreshortening costs more than it returns.
- **Second views must be synchronized to help.** Re-shoots, reference-video clips and split screens all drift by
  frames or poses; the truth-only two-view gain (halved error) has not been realised on generated video.
- **The video-to-4D model is not the motion source.** 17% amplitude, jelly legs; useful only as the
  non-articulated tier and an optional depth prior.
- **Source motion quality is now the ceiling.** Omni's fox strides 2.5x longer than H3's; we reproduce whatever
  the model produces, including short steps and low paw lift.

---

## 9. Known limits and next steps

- The far front leg still comes out at about 80% of the near leg's swing; the far hind at about 90%.
- Paw lift and stride length are the source video's.
- One character per clip; no face or hand tracking; parts hidden in frame 0 depend on re-seeding.
- Motion along the camera axis is regularised, not observed (rest prior, small depth change, optional R-DMesh
  prior).
- Concepts that change topology cannot be represented; the vertex-cache tier smooths fast motion (64 frames).

Current priorities are tracked in [workflow paths](docs/workflow-paths.md): qualify one reusable character
rig, then demonstrate multiple directly retargeted actions on it. The existing video-path investigations
(periodic completion, source prompting and consistent multi-view evidence) remain experimental work;
they are not prerequisites for direct action transfer or solutions to a failed skin bind.

---

## 10. Costs, assets, status

**Costs seen in testing:** RunPod A100 80GB secure cloud $1.59/hour plus the 100 GB volume (~$20/month); Omni
8 s clip ~$0.80, H3 similar; Hunyuan3D v3 text-to-3D ~$0.38 per asset. A full concept run is 15-25 minutes:
video 1-2 min, tracking 3-5 min (two rounds plus the crop pass), solves 5-10 min on the Mac, Blender 1-2 min,
R-DMesh prior ~3 min when used.

**Test assets:** `assets/fox.glb` (Khronos glTF sample Fox, CC-BY 4.0, rigged with Survey/Walk/Run: the
ground-truth character), `assets/test_creature.glb` (synthetic, for the self-test), and a Hunyuan3D v3 German
shepherd (`assets/gen/dog.glb`, generated via fal, not committed).

**Verified:** the full pipeline with mock stages; the Blender scripts (rig helpers, turnaround with tracking
renders, BVH apply with world-delta retarget, vertex baking, Alembic and morph-target export, previews with a
following camera); the RunPod agent and environment build; SkinTokens rigging; CoTracker3 tracking with crop,
colour filter, re-seeding and dedupe; the two-pass and multi-view IK; the clean-up; real Omni and H3 clips for
the fox and the dog; the ground-truth harness with gait metrics; the original unit-test coverage. The current local checkpoint passes 135 tests (`pytest -q`); this is software validation, not animation acceptance. The Modal
images are untested; RunPod is the maintained path.


### Playback boundaries

Use `animagic concept ... --playback loop` to request steady repeated cycles, or
`--playback one-shot` to request a completed action with a settled ending. These
record generation intent; they do not certify or automatically trim the result.
Validate an in-place skeletal bake with
`animagic check-playback bake.npz rig_data.npz --mode loop` (or `--mode one-shot`).
See [the playback workflow](docs/playback-boundaries.md) for measured cycle selection,
closed-loop export timing, stop checks and the fox comparison.


### Final motion quality gate

Tracking-based concepts also record per-bone/subtree observation coverage and
unseen intervals, including when tracks are cached. Use `animagic
check-observations <rig_data.npz> <tracks.npz> --report <report.json>` for a local
inventory. Evidence gaps are also carried into the workflow review report; they do not imply recovered hidden motion.
See [the automated workflow continuation](docs/automated-workflow-next.md).

Every concept now reimports and checks its selected exports, including inferred paw regions, floor contact,
deformation, and the requested loop/stop boundary. `summary.technical_export` records numeric eligibility;
final `summary.export` additionally requires current workflow reviews. Unapproved or rejected candidates
remain in `summary.candidate_export` with CLI exit code 2. Use
`animagic check-motion <concept-directory>` to recheck saved work locally. See
[the technical result contract](docs/motion-quality-workflow.md) and
[the full review process](docs/animation-workflow.md).

### Rig qualification before motion generation

`prepare` now checks the actual rigged GLB with independent limb pose probes and
distal skin-weight/deformation checks. `concept` stops before video generation or
tracking when the rig needs review. Run `animagic check-rig <name>` for the local
report and two-view pose sheet. See [rig qualification and SkinTokens findings](docs/rig-qualification.md)
for thresholds, limitations, the existing-asset results, and the explicit diagnostic override.


### Reproducible animation review

See [the shared workflow changes](docs/pipeline-restart.md) for anatomical rig
profiles, `benchmark-recovery`, local `replay-tracks`, and hash-bound
`review-animation` records. Candidate files stay accessible when quality fails.
`technical_status` describes numeric checks; final `status`/`export` also require
current motion, deformation, playback, engine and visual evidence. The Salvage
profile remains experimental because the known-motion comparison regressed.

Experimental saved-motion completion is available with `animagic complete-cyclic`.
See the [Salvage completion evidence and usage](docs/salvage-cyclic-completion.md)
for profile requirements, benchmark improvements and the still-rejected source
result. Completion remains opt-in and does not approve motion or skinning.
