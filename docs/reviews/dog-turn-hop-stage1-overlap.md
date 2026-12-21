# Turning hop: more history during ActionMesh pose generation

**Result: rejected as a recovery candidate. More Stage I history reduces some
tracked-mesh stretching, but the jump shape is still broken, late ribbons remain,
and held-ending vertex motion increases. All replay controls pass exactly.**

The user redirected the work to ActionMesh recovery before further SkinTokens
fitting. SkinTokens remains the intended final skeleton. This trial produces
unrigged recovery diagnostics; it does not replace that delivery contract.

## Hypothesis and controls

The original 31-frame, 6-fps hop uses 16-frame Stage I generation windows with
stride 15: frames 0–15, then 15–30. Only one prior latent conditions the second
window. The independent spatial readout already has broken limbs at frame 17,
while Stage II adds severe late sheets and ribbons. This association with the
window handoff is a hypothesis, not proof of a boundary bug.

Change only the Stage I window policy to stride 8: 0–15, 8–23, 15–30. The second
window shares eight already-generated frames, and the final window shares nine
because the upstream chunker shifts its endpoint. Keep the same 31 RGBA inputs,
opening latent and mesh, model weights, 30 denoising steps, guidance and Stage II
stride 8. The seed policy remains 44 plus window index. Changing window membership
also changes per-frame random-noise assignment and future image context; this is
a window-policy test, not an isolated proof about history length alone.

Reuse the saved anchor instead of regenerating it. Stop if the unchanged first
Stage I window differs from the original by more than 1e-5 in latent coordinates,
the spatial opening does not reconstruct exactly, or the complete frozen-latent
Stage II replay differs by more than 1e-5 in mesh coordinates. Inputs, baseline
rejections, worker and upstream source snapshots are hash-bound in the protocol.

Independently decode all candidate shapes through the same spatial VAE first;
then run the original mesh tracker on baseline and candidate latents. Do not add
shape repair, smoothing, heading correction, rig constraints or manual landmarks.
Budget: one three-window Stage I candidate, 31 spatial readouts and two Stage II
decodes, bounded by a 2,100-second worker timeout. No parameter sweep.

## Review and interpretation

Compare source / original / candidate in separate shape and tracking comparisons,
at all 31 native samples from opposing sides and a quarter view. Reuse the frozen
baseline cameras and verify the candidate fits inside them. Focus on jump limb
continuity, later tearing, retained action and ending drift. Low strain or fewer
disconnected components cannot approve missing or wrong limbs.

Independent shapes have changing topology; only tracked surfaces support
cross-frame vertex and rest-edge measurements. Surface-set disagreement is not
ground-truth error. The source camera, global heading, hidden limbs, root travel,
floor contacts and physical plausibility remain uncalibrated. No rig, skin,
export, engine or generalization result is implied.

Artifacts: `experiments/out/dog_turn_hop_stage1_overlap/`.
Preparation, GPU worker, dispatch, measurement, rendering and packaging scripts
are `experiments/*turn_hop_stage1_overlap*.py`. The original hop, independent
shape diagnosis and prior rejected rig fits remain unchanged.

## Results

The first 16 Stage I latents match the saved baseline byte for byte. Their
independent shape vertices and faces also match exactly, and the first 16 tracked
meshes are identical. Replaying all 31 original latents through Stage II produces
the original vertices and faces exactly. The spatial opening independently
reproduces the frozen anchor exactly. Thus the later differences are associated
with the changed Stage I window policy, not an unmatched opening or decoder replay.

| Diagnostic | Original | More Stage I history |
| --- | ---: | ---: |
| Worst-frame p95 absolute log edge-length ratio | 1.8590 | 1.6608 |
| Jump frame 17: edges over 2× rest length | 13.22% | 8.54% |
| Jump frame 17: triangles below 10% rest area | 1.00% | 1.52% |
| Final frame: edges over 2× rest length | 19.56% | 13.60% |
| Final frame: edges over 3× rest length | 11.79% | 8.24% |
| Final frame: triangles below 10% rest area | 2.77% | 1.61% |
| Held ending: mean per-transition p95 vertex step / opening height | 4.83% | 7.71% |

The held-ending statistic covers transitions 24→25 through 29→30 (4–5 seconds),
at 6 fps. It includes whole-body movement, legitimate tail motion and deformation;
it is not a root-aligned foot-jitter metric or a velocity in physical units.

Independent frame 17 still has visibly incomplete/broken limb surfaces and
detached parts: 143 nonzero-area components versus 123 originally. The largest
component holds 97.24% of area versus 95.93%, which does not establish anatomical
continuity. Later independent shapes remain recognizable dogs, with changing
limb arrangements, rough surfaces and detached pieces. At the final frame the
largest component fraction regresses from 99.44% to 96.32%.

The tracked candidate has a more recognizable body in some later views, but
long ribbons still connect displaced limb/body surfaces. Frame 17 remains
unusable, and no source-fidelity or physical-contact qualification is inferred
from the improved global strain statistics. More temporal history alone is
insufficient for this case. This does not uniquely distinguish a Stage I latent
prediction error from spatial VAE/extraction limitations, nor identify a specific
tracking-network defect.

## Review, validation and disposition

Agent inspection covered every changed sample (frames 16–30) in 12 ordered
source/original/candidate contact sheets: independent and tracked outputs, opposing
sides and quarter view. Full-size jump and ending images and the full-size
comparison layout were also inspected. Frames 0–15 reuse the prior visual review
with exact latent, independent-mesh and tracked-mesh equality checks. Early render
images are reused only after per-frame geometry and topology equality. Candidate
screen bounds pass for every frame/view; there is no adaptive camera or crop.
This is ordered-frame visual inspection, not a claim of real-time player review.

Six comparison MP4s contain all 31 samples at native 6 fps, without interpolation,
and decode fully. Corresponding GIFs and contact sheets are saved. The new
`workflow-review.json` binds the agent decision and artifacts; explicit user
acceptance remains null, export remains false and all baseline rejections persist.

One cached A100 session completed: imports 265 seconds, three Stage I windows
325 seconds total, and the two Stage II decodes 61 seconds total. The full worker
took 955 seconds and the pod session 1,030 seconds. All 78 remote manifest files
were retrieved and hash-verified; the GPU is stopped with recorded EXITED status.
No new source video, Stage 0 anchor, SkinTokens inference, rig fit or game export
ran. Input hashes and the exact executed worker are preserved.

Keep this as evidence that the upstream window policy influences damage, not as
a default or completed fix. The next investigation should stay at the failed
pose/shape reconstruction itself; another rig repair or blind overlap sweep would
not resolve the remaining ambiguity. No additional GPU test is started here.
