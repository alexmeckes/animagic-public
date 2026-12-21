# Animation review: Salvage / turning jump / reusable authored workflow

## Intent and provenance

- Path: experimental video-conditioned authored motion, within video-driven work.
- Rig: existing 22-bone Salvage SkinTokens rig and original weights reused.
- Computation: local NumPy/SciPy; no GPU, new rigging or video-generation service.
- Active target: the existing one-shot turning jump, preserving the heading fix.
- Manual inputs: action family/phases, bounds, named bones, surface regions,
  source point observations and fixed camera. No automatic video interpretation.
- Baseline: `experiments/out/salvage_jump_heading_fix/candidate.npz`, immutable.
- Recipe: `profiles/authored/salvage-jump.json`; all external inputs pinned.
- Candidate: `experiments/out/salvage_authored_workflow/candidate.npz` and BVH.
- Source: existing 120-frame / 24 FPS AI jump, including its unrequested turn.
- Reproduce: `animagic authored-motion profiles/authored/salvage-jump.json NEW_OUT --fit`.
- Audit without refitting: `.venv/bin/python experiments/audit_authored_workflow.py`.

## Controlled trial

Hypothesis: extracting the corrected jump's continuous channels, heading-aware
IK, surface anchors and bounded source fit into a recipe interpreter reproduces
the motion without experiment imports or character-specific indices in the core.
The slice changes the construction interface, not the action's assumed physics.

Budget: one compilation, one fit (maximum120 solver evaluations), no sweep or
bounds expansion. The fit converged in10 solver evaluations; finite-difference
residual calls are additional. It used48 fit observations. The22 reserved points
are inspected only after fitting and remain development regression evidence.

| Measure | Authored seed | Fitted candidate |
| --- | ---: | ---: |
| Fit source mean error, pixels | 43.876 | 26.088 |
| Reserved source mean error, pixels | 47.162 | 27.962 |
| Reserved worst error, pixels | 197.868 | 104.945 |
| Continuous half-frame floor penetration, rig units | 0.00015515 | 0.00015515 |
| Whole-mesh edge stretch p99 | 1.2745 | 1.3154 |
| Whole-mesh maximum edge stretch | 5.3205 | 6.9248 |

Image alignment improves while stretching worsens. This remains a candidate,
not an approved animation. Crouch, torso, arm-back and elbow parameters saturate
their bounds; no expansion is authorized by the metric improvement alone.

Known controls cover a separate synthetic blended leg, fixed support through a
crouch, full-surface rigid heading with translated root at subframes, antiparallel
alignment, known-source parameter recovery, withheld-coordinate isolation and
BVH reload. Invalid mappings/regions/channels/bounds and changed hashes fail.
The CLI control verifies no cloud backend/provider is initialized and no output
is automatically approved or overwritten.

The saved corrected jump, reconstructed at the same parameters, agrees to
floating-point precision (rotation max below5e-15, joint max below6e-16).
`integration-audit.json` records full-mesh parity and seed/candidate BVH reload
errors with exact hashes. Maximum reloaded skin error is2.285e-6 rig units,
within a5e-6 bound for the existing six-decimal BVH serialization; the original
1e-7 audit bound was too tight for accumulated offset quantization. No motion or
fit was changed to pass this serialization check. These checks establish implementation parity and
serialization, not motion generalization to a second real animation/character.

## Separate completion results

- Implementation checks:24 tests pass across authored motion, workflow reviews,
  direct motion and shared measurements.
- Source identity/timing: pinned existing video; frame count/FPS/resolution checked.
- Whole skeleton and skinned heading: known controls pass. Source depth unknown.
- Deformation: stretching regression retained; binding remains unqualified.
- Visual/action decision: no new visual approval. Previous jump feedback is
  historical evidence only; the newly fitted candidate has not been reviewed
  through full playback.
- Export: NPZ/BVH produced and numerically reloaded. No new Blender/GLB or engine
  playback acceptance. Half-frame recipe checks do not replace native-bake checks.
- Delivery/default promotion: needs_review; shared workflow approval remains empty.
- User feedback: no user acceptance attributed to this new integration.
- Outcome: retain the experimental reusable runner; do not promote its jump
  priors or fitting objective as general video reconstruction defaults.

## Next evidence

Automate reviewable observations/phases without silently inventing hidden limbs.
Add actual surface support/clearance constraints using a known feasible-motion
control, and integrate the existing native-export subframe checks. More recipes
should test the shared interface; merely moving more hardcoded scripts is not
proof that arbitrary AI video can be animated automatically.


## Review provenance

Codex agent / 2026-09-13: implementation parity and numeric BVH reload accepted
within the scopes above; visual, native-bake and target-engine stages not checked.
Exact review, candidate, code and audit hashes are saved beside the artifacts in
`review-hashes.json`. Existing rejected animation artifacts and reviews remain
unchanged. No solver default, rig qualification or user acceptance is inferred.
