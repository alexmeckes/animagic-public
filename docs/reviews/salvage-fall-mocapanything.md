# Salvage fall: MoCapAnything V2 custom-rig trial

The requested video-to-animation trial ran on the saved deckhand and AI fall.
**Reject the candidate for animation delivery.** The raw joint positions collapse
toward the root, while predicted rotations produce tangled, unstable limbs.
A separate known-neutral control also fails. This is evidence against this
integration on this character, not proof that the research method cannot work.

## Intent and provenance

Novel-motion video reconstruction: existing conditioned SkinTokens deckhand rig,
the same five-second AI step/reach/fall/prone-finish video, and no donor animation.
The trial uses the saved 64-frame, 12.8 FPS matted derivative previously supplied
to R-DMesh. Original source is 120 frames at 24 FPS; its resampling is FFmpeg's
uniform FPS conversion, not new motion generation. Export and review preserve
the derivative's five-second clock. One shot, root-relative; world travel and
floor placement remain unknown.

Local Apple MPS ran DINOv2-large, T5-base and MoCapAnything V2. No new RunPod, fal,
R-DMesh, SV4D or SkinTokens job. Existing rig/skin qualification is unchanged.
Feature extraction took 12.80 seconds; the 64-frame learned prediction took
3.85 seconds, excluding installation, model downloads, loading and review.
The 16-frame neutral diagnostic took 1.23 seconds.

Upstream: [MoCapAnything](https://github.com/phongdaot/MocapAnything), commit
`c99fb22c2f6001958c73c197065322b98ca0b93b`.
The upstream README identifies this release as a clean reimplementation, not
the original code producing the paper's experiments. We used its custom-rig
configuration and strict checkpoint loading, with the adapter deviations below.
Model repositories and exact revisions are in `model_sources.json`; file hashes
are in `workflow_review.json`, beside all artifacts under
`experiments/out/salvage_mocapanything/`.

## Custom-rig adapter and assumptions

- The existing 22-joint rig supplies heads, parents and names directly, replacing
  upstream's FBX/dataset preprocessing. Bone tails do not define child offsets.
- Canonical coordinates map Blender `(x,y,z)` to `(x,z,-y)`; the reference pose
  uses the saved camera's x-right/y-up/+z-toward-camera basis. Root rotation links
  these bases; child reference rotations are identity. Mathematical neutral FK
  and inverse conversion agree below `1e-15`. This verifies conversion, not the
  network's learned orientation handling.
- Fresh transparent rest render uses the same noise material and camera.
  Existing black-matted video uses threshold 24 and external contour fill to
  recover a foreground silhouette, retaining dark interiors. White compositing,
  bounding crop and 10% padding follow upstream's supplied-alpha branch. Exact
  original alpha was not saved; this differs from fresh BRIA segmentation.
- Scale comes from twelve yawed neutral skeletons, independent of the fall.
  Reference-only memory follows upstream's custom-rig fallback. Only the root
  position is marked static; no rotations are frozen from missing calibration
  motion. These choices need validation against the official preprocessing path.
- T5 uses upstream name cleanup and attention-masked mean pooling. Both spine
  names become `Spine`, as recorded in `joint_names.json`. DINO uses all 257
  tokens per frame, float16; the motion network uses float32. There was no CUDA
  comparison or official released-example reproduction in this trial.

## Bounded trial and diagnostic

Hypothesis: a learned arbitrary-skeleton model can recover the complete fall
where sparse feature correspondence failed. One full-sequence inference; no
parameter sweep or skin adjustment. Review raw predicted positions and the
skeleton reconstructed from predicted rotations separately before applying skin.

`input_sheet.jpg` verifies visible upright, reach, fall and prone phases in the
actual preprocessed inputs. `comparison.mp4` and `comparison_sheet.jpg` compare
input, positions, rotation FK and a 60-degree rotation-FK view. Orange marks
right joints, blue left; the root stays fixed. Colors identify the output
channels, not verified recovery of left/right identity. The sheet samples
0, 1.25, 1.875, 2.1875, 3.125 and 4.921875 seconds.

| Diagnostic | Result | Meaning |
| --- | ---: | --- |
| Fall prediction finite / frames | Yes / 64 | Inference executed, not quality approval |
| Median raw bone-length relative error | 69.69% | Positions fail to preserve the supplied skeleton |
| 95th percentile raw length error | 89.37% | Widespread geometric failure |
| Mean positions vs rotation-FK distance | 0.2346 rig units | Two prediction stages disagree substantially |
| Rotation-FK length max absolute error | 4.56e-8 rig units | FK preserves lengths by construction |
| Diagnostic BVH roundtrip max error | 1.83e-6 rig units | Saved rotations/positions survive export |

Observed: already at frame zero the predicted positions are tightly clustered
and the rotation skeleton has extended/crossed limbs inconsistent with the
upright input. Landing and final prone poses remain visibly wrong in both
views. Preserving bone lengths does not rescue action fidelity.

That new failure justified one additional control: sixteen exact repeats of the
known rest-reference image features, paired with their known reference skeleton.
Mean positional error is **0.2889 rig units** (maximum 0.6639); rotation-FK mean
error is **0.3538**. The known reference spans 0.7236 along its widest coordinate.
This control fails before difficult fall dynamics or new occlusion enter the
input. It is not an independent held-out animation benchmark.

Inferred: learned pose/rotation recovery or input compatibility is failing.
Unknown: whether the cause is adapter normalization/reference conventions,
feature/runtime compatibility, or limited generalization to this stylized rig.
This experiment cannot attribute the failure specifically to SkinTokens, the
fall video, or MoCapAnything's architecture.

## Stage decisions and delivery

Agent review, 2026-09-11; exact hashes in `workflow_review.json`.

| Stage | Decision | Evidence / limit |
| --- | --- | --- |
| Input/coordinate preflight | accepted for diagnostic trial | Neutral mathematical roundtrip and input crops; rig remains unqualified |
| Source action | accepted for agent testing only | Same saved source and visible phase progression; no new user acceptance |
| Whole-body motion | rejected | Raw position/rotation comparison and known-neutral failure |
| Surface contacts / skin deformation | not_checked | Stopped before applying this rejected motion to the mesh |
| One-shot ending | rejected for motion fidelity | Final skeleton does not match prone finish |
| BVH roundtrip | accepted technically | 64 frames / 12.8 FPS and measured roundtrip error |
| Engine playback / generalization | not_checked | No engine or held-out animation test |

`diagnostic_root_relative.bvh` is a diagnostic artifact, **not an approved
animation**. No production defaults changed and no skin repair was attempted.
Earlier rejected candidates remain rejected. No user acceptance is inferred.

Next evidence: reproduce one released example in this environment with its
official reference tensors. If that works, compare the deckhand adapter against
the official custom-rig preprocessing using known articulated renders. If it
fails, diagnose feature/model/runtime compatibility first. Keep the deckhand and
fall as the active target; the released example is only an integration control.

## Reproduction

The isolated environment is `experiments/out/salvage_mocapanything/venv`.
`requirements-freeze.txt` records dependencies; pinned model/source revisions
are listed above and in `model_sources.json`. Preserve original trial outputs
before rerunning. With those dependencies and assets present:

```sh
/Applications/Blender.app/Contents/MacOS/Blender -b --python experiments/render_salvage_mocapanything_reference.py
experiments/out/salvage_mocapanything/venv/bin/python experiments/salvage_mocapanything.py prepare
experiments/out/salvage_mocapanything/venv/bin/python experiments/salvage_mocapanything.py features
experiments/out/salvage_mocapanything/venv/bin/python experiments/salvage_mocapanything.py predict
.venv/bin/python experiments/review_salvage_mocapanything.py
experiments/out/salvage_mocapanything/venv/bin/python experiments/salvage_mocapanything.py control
```
