# Beagle hurdle: separate image travel from pose recovery

**User feedback after the comparison: the pre-jump pose is still wrong.**
The centered result remains rejected as an animation. At roughly1.3–1.8seconds,
the source folds its front legs into a crouch while the recovery reaches them
forward and misses the visible chest/leg compression. This is a distinct upstream
pose error, not merely the previously reported distal-paw deformation. The review
record preserves the torso improvement but must not use it to qualify the action.

Centering removed the catastrophic torso elongation in this trial. The dog remains
compact through the window transition, landing and finish, while the leap's pose
sequence remains recognizable. Distal paws still distort, especially during landing
and the final stance. This is an improved **raw surface diagnostic**, not a completed
original-mesh animation or qualified world-space hurdle jump.

This is a bounded repair experiment for the
[failed hurdle reconstruction](dog-actionmesh-hurdle.md). The failure was already
present in raw ActionMesh geometry. It did not originate in original-mesh transfer,
SkinTokens weights, or skeleton fitting.

## Frozen test

Reuse the same five-second end-conditioned source, the same 31 selected frames at
6 fps, and the same masked RGBA pixels. Translate each frame so the alpha >127
silhouette bounding-box center is at the fixed canvas center. No per-frame scale
change, image interpolation, generated view, temporal smoothing, or pose repair.

Every nonzero-alpha pixel is preserved exactly, with zero clipping. Save the
integer translation and its inverse for every frame in
`experiments/out/dog_actionmesh_hurdle_centered/image-space-trajectory.json`.
This path is a **pose-dependent image-space descriptor**, not a recovered root
joint or calibrated 3D trajectory. Removing vertical translation also removes the
image-space jump arc; recovering useful local poses alone will not complete the
world-space jump.

The model still uses its default shared sequence crop. Consequently, this changes
both screen translation and effective image coverage: the opening dog's width is
25.3% of the padded crop before and 29.1% afterward. Small nonzero-alpha remnants
continue to widen the crop. They are deliberately retained to keep the masks fixed.
The test does not isolate translation from crop occupancy or anchor-mesh changes.

Keep seed 44, default 100/30 inference steps, cached ActionMesh runtime, all frame
times, and the failed baseline immutable. The budget is one completed inference;
infrastructure failures before submission are recorded separately. Review raw
shape before deciding whether transfer or fitting is appropriate.

## Evidence and interpretation

All 31 centered silhouettes were inspected in ordered sheets. The visible head,
body, paws and tail remain intact. This inherits the source's limitations: the
approach includes a long crouch, settling extends into the final second, and a
single view cannot establish hidden-paw contact or calibrated obstacle clearance.

Compare native geometry using edge-length ratios relative to each run's own first
pose, their absolute log-strain p95, the fraction of edges stretched above 3×, and
Y extent relative to the opening. Edge strain is rigid-transform invariant. Y
extent is only a fore/aft proxy and changes with orientation. Different runs can
have different topology; these comparisons do not assume matching vertex indices.
The previous hand-selected torso slabs must not be silently reused on a new mesh.

Numeric descriptors support, but do not replace, inspection of all raw poses from
both sides. No original-rig, contact, game-engine, seamless-loop or generalization
acceptance follows from this experiment. The prior failed recovery and explicit
user rejection remain preserved.

## Reproduction and receipts

- `experiments/center_dog_hurdle.py`: prepare an isolated case, preserve source
  hashes, exact visible-pixel roundtrip, trajectory, and review sheets.
- `experiments/dispatch_dog_hurdle_centered.py`: reconcile job receipt, run one
  inference, download deformation arrays, and stop the dedicated pod.
- `experiments/compare_hurdle_centering.py`: native geometry descriptors.
- `experiments/package_hurdle_centering.py`: same-timestamp source/before/after
  comparison from both sides, with fixed per-run framing and no invented poses.

The case's `protocol.json` freezes the hypothesis, baseline hashes and measurement
definition; its conditioning review binds to the exact input provenance. GPU and
final geometry results are recorded separately in `workflow-review.json`.

## Result

All 31 recovered poses were inspected from ±X in three ordered sheets against the
same-time centered input sheets. Body and head stay compact after frame 16, where
the baseline developed a long flattened torso. Compression, extension and front-first
landing orientation are still visible. Paws remain thickened, twisted or shortened
in several landing/settling poses; they are not accepted as finished anatomy. The
tail also becomes thin during some poses. No real-time playback review is claimed.

| Descriptor, relative to each run's opening | Original conditioning | Centered conditioning |
| --- | ---: | ---: |
| Final Y extent ratio | 2.114× | 1.074× |
| Final edge absolute log-strain p95 | 2.019 | 0.814 |
| Worst-frame edge absolute log-strain p95 | 2.095 | 0.841 |
| Final fraction of edges stretched beyond 3× | 12.42% | 1.06% |

The initial recovered meshes differ: 19,989 versus 20,000 vertices. These are
within-run relative descriptors, not exact cross-mesh anatomical measurements.
No numerical result establishes contact, bone motion or hidden-side correctness.

The full installed upstream pipeline/config snapshots confirm a 16-frame temporal
context with slide 15, so the previous failure coincides with the second window.
The new result crosses that same boundary without the gross elongation. This is
evidence for the conditioning change as a useful repair on this case; it does not
prove the window machinery has no role or separate centering from crop occupancy.

One new inference completed: seed 44, default steps, 31 poses, 40,000 triangles.
Model loading after imports took 22.5 seconds and inference took 255.7 seconds.
The successful pod session took 658.0 seconds, largely including slow initial
imports. A snapshot during imports showed a storage wait and 0% GPU utilization.
Prior infrastructure attempts are preserved: one upload failure, one provider
status-read failure, and one submitted job interrupted by connection failures.
That interrupted job had an empty persistent log and no retrievable output; partial
compute is unknown. A reconciliation boot retrieved its state, and the final run
used longer bounded read retries without retrying job submission. Final GPU state:
**EXITED**. No new video generation, TypeSafe API call, dense transfer, skeleton fit
or SkinTokens inference occurred.

`comparison.mp4` / `.gif` shows source, failed raw recovery and centered raw recovery;
`comparison-opposite.mp4` / `.gif` repeats the comparison from the other side. The
camera is fixed within each run but framed separately between runs. The video
repeats the 31 native 6 fps samples at 24 fps; the GIF repeats a one-shot, not a
qualified seamless loop. `dog-actionmesh.glb` is a morph diagnostic, not a rig.

Retain this candidate as evidence that preprocessing can prevent catastrophic
shape failure before rigging. Keep it experimental. The remaining work is local
paw fidelity and a justified trajectory/contact model before original-mesh/rig
delivery. The saved 2D offsets must not be relabeled as recovered 3D root motion.
