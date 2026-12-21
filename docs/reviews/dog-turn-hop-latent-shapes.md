# Turning hop: independent per-frame shape diagnosis

**Result: useful diagnosis, rejected as an animation. Independent decoding avoids
the severe late ribbon deformation, but produces noisy surfaces and broken limbs
at the jump. Both the spatial readout and temporal mesh deformation need scrutiny.**

Same original beagle, source video and 31 frozen Stage I motion latents. This
diagnostic bypasses Stage II temporal vertex displacement and extracts a separate
surface from each latent using the original TripoSG spatial VAE. It tests whether
the predicted shapes are already damaged before shared mesh-point tracking.

## Method and controls

Use the cached spatial VAE in float16, the original flash extractor at octree
depth 9 and bounds ±1.005, and pinned TripoSG commit
`fc5c40990181e2a756c4e0b1c2f4d6b5202faf8c`. Preserve the original latents bytewise;
cast the float32 Stage I predictions only for spatial decoding. Use the recorded
native-to-export axis mapping without pose-dependent alignment or scaling.

The opening latent reproduces the original 19,829-vertex anchor **exactly**, both
vertices and faces, after the original seed-44 mesh postprocessing. The declared
2.5%-height control tolerances were not needed: both measured differences are
zero. This validates the opening decode and coordinates; it does not establish
that every later latent or its spatial readout is correct.

Comparison previews retain all raw extracted triangles, including detached
components. Only unused extraction-grid vertices are omitted from render buffers
and surface measurements; no component filtering, remeshing, decimation,
smoothing, pose correction or geometry repair is applied. The worker's raw vertex
bounds and boundary fractions include unused grid points and must not be treated
as surface bounds or clipping evidence. Use `measurements.json` instead.

The original recovery has constant topology. The independent shapes have changing
vertex counts and topology, with no shared vertex identities, skeleton or skin.
They are a diagnostic readout, **not a game-ready animation**. No new source video,
Stage I inference, Stage II inference, SkinTokens, rig fitting or original-mesh
transfer ran in this experiment.

## Observed result and interpretation

All 31 poses were inspected beside the source and baseline in three views, using
12 contact sheets plus full-size inspection of the critical jump and final pose.
The opening agrees visually as well as numerically. Early broad poses are similar
between the two reconstructions, while independent surfaces become visibly rough
around the head, ears and paws. At frame 17 (2.83 s), independent decoding already
loses limb continuity and produces detached pieces. It is not a clean anatomical
target hidden behind a bad temporal decoder.

From frame 18 onward, however, the independent shapes recover a recognizable
body and separated legs while the original tracked mesh develops severe stretched
sheets and crossed surfaces. The final independent pose retains the dog's body
structure instead of the original collapsed, ribbon-like mesh. Roughness, paw
quality and temporal consistency remain unqualified. The broad action is visible,
but these diagnostic cameras are not calibrated to the source; source-facing,
articulated fidelity and root motion have not passed acceptance checks.

| Frame | Time | Symmetric surface discrepancy p95 / opening height |
| --- | --- | --- |
| 0 | 0.00 s | 1.10% |
| 15 | 2.50 s | 3.34% |
| 16 | 2.67 s | 2.66% |
| 17 | 2.83 s | 14.10% |
| 18 | 3.00 s | 19.57% |
| 30 | 5.00 s | 19.93% |

The nonzero opening surface discrepancy comes from comparing the raw dense
extraction against the postprocessed anchor using independently sampled points;
the controlled, identically postprocessed anchor comparison is exactly zero.
The frame-17 independent mesh has 123 nonzero-area components; its largest holds
95.93% of surface area. At frame 30 it has 35 components and 99.44% in the largest.
Small-area damage can still destroy a paw, so those fractions do not approve it.

**Inference:** the severe late ribbons are associated with the temporal
displacement/correspondence stage: they are absent from spatial decoding of the
same latents. Separately, the failed jump shape exists without that temporal
stage. This does not uniquely attribute spatial failure to Stage I rather than
the spatial VAE/extractor, or identify a particular bug inside Stage II.

The next bounded candidate is to test the existing clean rig against a few
critical independent shapes and source poses (opening, takeoff, frame-17 jump,
landing and ending), bypassing learned vertex displacement. Use fixed bone
lengths and reviewed anatomical correspondences, and keep missing or ambiguous
limbs explicit. Test pose fidelity before any full-sequence fit or transfer;
nearest-surface distance alone must not approve a wrong limb assignment. This is
a proposed experiment, not an implemented fix or permission to reuse the rejected
surface as accepted motion. No shared defaults are promoted.

The user subsequently chose [surface-guided tracking refinement](dog-turn-hop-surface-guided.md)
before a rig fit. That local trial reduces ribbons but preserves wrong limb
arrangements and worsens bidirectional surface coverage. The rig-fit proposal
above has not been run.

## Verification and artifacts

Artifacts: `experiments/out/dog_turn_hop_latent_shapes/`. The three comparison
movies show source / existing tracked mesh / independently decoded shape at the
same 31 native samples, 6 fps, from opposing sides and a quarter view. Cameras are
fixed across methods and time. No interpolated poses are inserted.

One bounded A100 job decoded all 31 shapes. Imports took 257 seconds, model
loading 11 seconds, and extraction approximately 190 seconds; total worker time
was 473 seconds. The full pod session took 527 seconds. All 40 manifest files
were retrieved and hash-verified, including incremental retrieval of every mesh.
The GPU was stopped and its EXITED state recorded. The original source, latents,
baseline geometry and rejection reviews remain immutable.

Surface-set discrepancy is measured with 20,000 area-weighted samples per mesh,
seed 442, and symmetric nearest-sample distances divided by opening body height.
This measures disagreement between the two reconstructions, not ground-truth
accuracy. Do not compute cross-frame edge strain on independently changing
topologies. Connected-component statistics are not anatomical acceptance gates.

The frozen protocol, executed worker, upstream snapshots, weight hashes,
opening control, run record and GPU receipt preserve provenance. Local scripts
`prepare_turn_hop_latent_shapes.py`, `run_turn_hop_latent_shapes_gpu.py`,
`dispatch_turn_hop_latent_shapes.py`, `render_turn_hop_latent_shapes.py`,
`measure_turn_hop_latent_shapes.py`, `package_turn_hop_latent_shapes.py` and
`validate_turn_hop_latent_shapes.py` are in `experiments/`.
