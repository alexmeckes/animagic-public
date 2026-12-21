# Salvage: natural, slightly goofy fall

Active source revision after the user rejected the previous generated tumble as
an unnatural way to fall. The new brief is a casual step, a boot scuff, one failed
catch-up step, hands reaching forward, and a soft belly landing. The character
stays down and settles; getting up is a separate action.

One five-second fal video, using the exact same prepared deckhand, tracking
render and camera as the rejected source. The cached conditioned 22-joint
SkinTokens rig and fit4 weights remain unchanged. No fresh rig inference or
compression fit. Runner: `experiments/salvage_goofy_fall.py`; output:
`experiments/out/salvage_goofy_fall/`.

The changed hypothesis is source plausibility: simplify the action and let a
clear trip cause continuous forward momentum at normal speed. Check weight
transfer, support transitions, landing and settle before spending on GPU recovery.
Recognizable fall stages or a still final frame alone do not pass this review.
The previous clip remains rejected and is not a positive reconstruction target.

If the new source is credible, one bounded diagnostic recovery may reuse the
existing CoTracker/local IK/Blender path. Known rig failures, far-side occlusion
and absent hand/belly contact constraints remain limitations. No output is
accepted for the animation suite without separate motion/deformation review.

Current status: trial complete. Source accepted by agent for this stylized diagnostic trial; 3D animation rejected. The source shows a cartoony lead-in step, forward loss of balance, a hands/belly landing around 2–2.4 seconds, and a prone settle. Source review and its limitations are hash-bound in `source_review.json`.
No user acceptance inferred.

## Result and retained evidence

The source correction produced a clearer, slightly goofy fall: forward stumble,
hands/belly landing, prone rest. No user acceptance is inferred. One source video
was generated; the previous rejected source remains unchanged and rejected.

The same saved rig went through three GPU CoTracker passes and local two-pass IK.
The far upper arm, forearm and hand still had no accepted evidence. Reseeding added
1,172 points, but color filtering rejected 71.5% of that pass's nominally visible
observations. The source improvement does not solve hidden-limb reconstruction.

The 2D router passed at 1.032% of character height, against the unchanged 2%
threshold. Actual mesh review rejected the far arm held outward/upward and the
hovering, unconvincing landing. Preserve source acceptance and 3D rejection as
separate decisions.

On the frozen recovered motion, dense peak edge strain was 152.65% and fit4 was
270.30%. These are different-action results from the old tumble, not a controlled
claim of binding improvement. The retained GLB passes roundtrip at 0.0000972% of
body diagonal, but fails floor penetration, acceleration, foot deformation/contact
and settling checks. Final-second peak speed is 5.86% diagonal/sec versus the
1% settled-hold threshold. Generic foot metrics do not fully evaluate belly/hand
support; the visual failure independently prevents acceptance.

Agent review used timed source frames, synchronized sampled frames of the actual
export from source/opposite sides, pose sheets and numeric checks. Normal/slow
comparison videos and a skeleton overlay are saved. Target-engine playback and
impact subframes were not checked. Both pipeline and retained diagnostic exports
have hash-bound rejection records; their source stage is accepted by the agent.

The existing pod was stopped after tracking and was verified EXITED at completion.
The recovery invocation took 221.47 seconds including local work; this is not a
fresh SkinTokens inference benchmark. No new rig prediction, weight fit, R-DMesh,
ReCamMaster, parameter sweep or source regeneration occurred.

Output evidence lives under `experiments/out/salvage_goofy_fall/`: `reference.mp4`,
`source_review.json`, `completion.json`, and `review/artifacts.json`. Main comparison:
`review/comparison.mp4`; slow version: `review/comparison_slow.mp4`.

Next failing layer: hidden-arm motion and hand/belly support. Hold this new source
fixed while testing that recovery change; do not deform the mesh to disguise an
incorrect landing.
