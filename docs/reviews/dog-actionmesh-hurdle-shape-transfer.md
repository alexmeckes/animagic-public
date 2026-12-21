# Shape-preserved hurdle: transfer onto the original dog

The user endorsed the shape-preserved recovery (“Nice thats very good”) and
requested transfer. The same saved 31 poses now animate the original textured
beagle mesh. This is the novel-motion video-reconstruction path, delivered as
morph targets; no bone rig, SkinTokens inference, new source video, TypeSafe call,
or new GPU run occurred.

## Method and artifacts

Candidate: `experiments/out/dog_actionmesh_hurdle_shape_transfer/`.
Source: `dog_actionmesh_hurdle_shape/shape/output/`, frozen by SHA-256.

The existing dog dense-transfer method was retained: 64-vertex local rigid
patches, screened edge reconstruction with data weight 0.25, internal geometric
welding and restoration of original UV seams. Correspondence uses the original
anatomical target points and newly reviewed first-pose source landmarks; it does
not reuse the old jump's source coordinates. The side, opposite, front and top
calibrated views are saved. Interior/depth landmarks remain approximate; this
registration required human-like visual judgment, not fully automatic annotation.
There are no manually edited animation frames or temporal smoothing.

- `dense/dog-dense-transfer.glb`: five-second morph animation, linear interpolation.
- `dense/dog-dense-transfer.blend`: editable source scene.
- `comparison-quarter.mp4` / `.gif`: centered video, endorsed recovery, original dog.
- Side and opposite comparisons provide additional coverage.
- `dense/metrics.json`, `dense/roundtrip.json`, `workflow-review.json`: checks and review.

The first renderer attempt rejected an already normalized cached GLB before
rendering: applying normalization again was incorrect, and its prior export had
split three additional vertices. The completed renderer imports the exact original
generated asset, verifies its hash, and applies its recorded normalization once.
The failed log is retained; no recovery or transfer fitting was rerun for this fix.

## Evidence

| Check | Result |
| --- | --- |
| Original opening vertex error | 2.69e-14 |
| Rigid motion control error | 3.29e-14 |
| Original vertices / triangles | 23,554 / 40,000 |
| UVs and face indices before export | Exact |
| Embedded original texture after export | Exact bytes |
| Edge-strain p95 vs unconstrained transfer | 33.81% reduction |
| Paw fore/aft excursion vs unconstrained transfer | 99.42–100.06% |
| GLB reimport: 31 poses + 30 half-frame timestamps | Maximum vertex error 2.47e-7 |
| Export animation duration | 5 seconds |

Codex inspected every native pose from both sides and a three-quarter view, with
enlarged leap, landing and ending frames and selected source comparisons. The
original appearance is retained, the leap/landing are recognizable, and the paws
retain substantial shape. The tail still curls back at the ending, the crouch
is not exact, and the late recovery transition is carried through. Some shoulder
creases are visible in folded poses; collision-free deformation is not established.

The technical checks pass, but they do not establish full action correctness.
Ground contact, obstacle clearance, restored world trajectory, target-engine
playback, bone fitting, skinning and seamless looping remain unqualified. Global
image-space travel was removed upstream and has not been reconstructed here.
Previews display the native 6-fps samples repeated into a 24-fps MP4; the GLB
interpolates linearly. GIF repetition is for review, not an intentional action loop.

## Reproduction and workflow learning

The preparation script creates a new immutable case and copies the inherited
stage scripts with explicit paths. Run `prepare_hurdle_shape_transfer.py`, render
its calibrated source views, initialize and review its landmarks, then execute the
saved dense-transfer and render stages. `register_hurdle_shape_transfer.py` stores
this case's reviewed correspondence. `validate_hurdle_shape_transfer.py` verifies
the export and `review_hurdle_shape_transfer.py` packages the comparison.

Keep the approved recovered motion frozen while testing character adaptation.
Re-register a changed recovery anchor, preserve the target's original geometry
and materials, and verify the actual exported animation at time zero and between
keys. This successful surface-transfer check is not a SkinTokens or bone-rig test,
and does not promote solver defaults without independent cases.
