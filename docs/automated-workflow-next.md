# Automated workflow: isolate missing evidence from deformation

**Current delivery priority (2026-09-20):
[bounded agent finishing](agent-assisted-finishing.md).** Finish coherent
candidates with a small agent correction pass, measure its cost, and validate
the exported asset. The [spider finishing pass](reviews/spider-agent-finish.md)
is complete; continue from `video-guided/agent-finish/refined/` for remaining
contact and optional loop work. Further tracker research is optional.
The older next-step entries below remain historical evidence.

**Recommended human/humanoid AI-video path (2026-09-15):
[human-first video to game animation](human-first-game-animation.md).** The user
endorsed the smoothed Salvage game-action suite as a good workflow. For that
route, continue from the saved reference; contact-aware character adaptation
is its next substantive improvement. Animal video uses a separate, still
experimental route. The [current operating workflow](locked-animation-workflow.md)
selects by anatomy; older “current” milestones below describe historical
experiments.

**Earlier active direction (2026-09-13): [motion first, then character adaptation, then
skinning qualification](motion-first-direction.md).** User-approved course change:
stop extending the rejected opening-pose blends; isolate motion on a mannequin
and use a known 3D action through the same transfer stage. Historical experiments
below are evidence, not the current priority.

**Current architecture:** [standard-action retargeting and novel-motion reconstruction](workflow-paths.md).
The direct run is a promising alternative path, not validation of the SkinTokens/GPU
reconstruction pipeline. The earlier Salvage milestone was the motion/transfer
isolation described above. The sections below retain earlier hypotheses and results.


Current work: [shared pipeline changes and original-input Salvage restart](pipeline-restart.md).
The numerical control rejects promotion of the experimental posture/anatomy
profile; qualification and hash-bound review enforcement are retained.

Latest repair: [whole-body posture](salvage-whole-body-posture.md) reduces the
Salvage character’s persistent lateral lean using core bones and actual skinned
centerlines. Boot/cuff deformation remains unresolved; no animation acceptance
or shared-default promotion is claimed.

Previous follow-up: the [independent run control](salvage-independent-run-control.md)
uses identical skin and cameras and still exposes leg/cuff deformation. Motion
timing and binding both need work; retargeting a trusted source does not certify
target-character ground truth.

The authoritative working sequence and acceptance rules are now in
[Animation workflow](animation-workflow.md), with a reusable
[review record](templates/animation-review.md). This page is the supporting
experiment history. The active candidate has a
[current review record](reviews/salvage-running-contacts.md).

Latest Salvage experiment: [explicit running prior](salvage-running-prior.md).
Shorter support phases and actual boot contact-point velocity improve motion
diagnostics, at the cost of source fidelity, especially the arms. Keep inferred
contact schedules distinct from observations and evaluate material-point contact
motion rather than ankle speed alone. This is an experimental biped profile;
production defaults and visual approval remain unchanged.

The focus returns to reusable video-to-animation reconstruction. The authored
Salvage run is a reference experiment, not the new production path. Its manual
bone names, pivots, garment replacement and gait controls are not promoted to
universal rigging or solver defaults.

The active character is the Salvage deckhand. A direct [observation-gap trial
on its generated run](salvage-observation-gaps.md) was rejected for increased
jerk. Keep subsequent animation iterations and previews on Salvage; reference
benchmarks are supporting checks, not a replacement task.

The [Salvage whole-stride solve](salvage-whole-stride.md) now has an inspected
candidate. Forward-knee and contact constraints reduce deformation but trade
away articulation; it remains unpromoted and the previous run is preserved.

The next [fixed-motion binding repair](salvage-binding-repair.md) found thigh
weights on the upper back. A copied skin improves peak deformation while keeping
the fuller run's BVH identical. Preserving boot weights prevents a local
regression, but deeper-pose p95 strain still worsens; this is a partial repair.
The reusable lesson is to freeze motion and anatomical comparison regions when
testing skin changes, inspect the actual worst edges, and retain local-region
and independent-pose checks alongside a global peak. Do not restrict the motion
to compensate for an unrelated bad attachment. The coordinate-based repair is
not promoted as a universal skinning rule.

A follow-up removes the accidental width restriction that excluded the outer
hip and calibrates the skin against several poses. Both peak and p95 leg strain
now improve on the fixed run and separate pose challenges. See the follow-up
section in the same report. Reusable repairs should cover the full anatomical
surface, explicitly preserve protected regions, and exercise multiple joint
configurations before evaluation on separate configurations. The remaining cuff
and contact failures still prevent production promotion.

The [cuff repair](salvage-cuff-repair.md) then exposed a second class of failure:
separate clothing shells can open even while foot strain checks pass. Coupled
bindings plus inner cuff extrusions close the inspected openings, with an
explicit strain tradeoff. Add component/boundary and clothing-overlap review to
fixed-motion skin qualification. Keep topology changes and source-surface
correspondence explicit; do not infer attachment quality from strain alone.

## Implemented first slice

The subsequent [Salvage conditioned-run experiment](salvage-conditioned-run.md)
adds a repeatable export/engine qualification command for this character:

The user rejected its appearance despite passing technical checks. A numeric
pass now leaves the delivery pending visual review, and rerunning qualification
preserves a rejection tied to the same asset hash. Convincing whole-body motion
must be accepted before deformation conditioning; shrinking the gait to protect
the mesh cannot count as success.

The [motion-only skeleton test](salvage-skeleton-recovery.md) makes that failure
concrete: boot projection errors improve substantially, but the recovered 3D
motion still lacks a clear airborne phase. Tightening an arm prior also causes
torso lean unless posture is checked independently. Review whole-body motion
from the source view and an orthogonal view, explicitly label missing-limb
priors, and measure action semantics before reintroducing skin conditioning.

- Smooth joint bounds prevent between-key velocity discontinuities from hard
  clamps, even when sampled poses look acceptable.
- Deformation, sole height, sole orientation, slip and swing clearance must be
  checked together. Correct foot speed does not rule out hovering.
- Test target-engine interpolation at multiple sampling rates; file format
  interpolation flags alone do not establish playback behavior.
- Declare actor velocity and separate actor-relative loops from world contacts.
  Check fixed stance phases and coverage so short or empty automatic contact
  intervals cannot hide failures.
- Inspect posed materials as well as geometry. Camera rays can distinguish a
  bright intact surface from a hole. Set the import frame rate before comparing
  diagnostic poses.

These helpers and repairs remain scoped to this case. The broader held-out
validation below is still required before promoting shared solver defaults.

The shared tracking path now refreshes an observation inventory after loading
tracks, including cached tracks, before the final solve. The concept summary
links `observations/clip_XX.json`. This is diagnostic evidence, not an additional
approval gate. Existing motion/rig approval rules and solver weights stay intact.

Each bone has a direct dominant-weight region and a region containing its
descendants. Reports contain accepted frame-point counts, per-frame point counts,
coverage and all intervals without accepted evidence. Finite coordinates,
visibility >= 0.5 and absence of recorded rejection define acceptance. Legacy
rejection masks are recovered only by the existing verified cache loader;
unrecoverable provenance remains unknown. Both input files and the effective
mask are hashed. No rig, track or animation file is changed.

These are inferred skin regions, not joint confidence. One visible point cannot
prove joint rotation, depth or track identity. Overlapping subtree counts must
not be summed. Backward tracks before their query seed remain eligible. The
inventory does not combine synthesized views or assume they are synchronized.

Local command, from the repository root:

```sh
.venv/bin/animagic check-observations <rig_data.npz> <tracks.npz> --report <report.json>
```

## Saved-case evidence

`experiments/out/observation_workflow/results.json` records eight supported saved
clips across Salvage, goat, raccoon and fox. A ninth, older fox cache lacks vertex
indices and remains unsupported; its identity mapping is not guessed.

For Salvage's 192-frame, 24 FPS take:

| Region including descendants | Frames with accepted evidence | Longest gap |
| --- | ---: | ---: |
| Left upper arm | 100% | 0 s |
| Right upper arm | 0% | 8 s |
| Left thigh | 100% | 0 s |
| Right thigh | 84.375% | 0.208 s |

The raccoon jump has some evidence in every nonempty subtree, yet its existing
deformation checks fail. Missing evidence is therefore not a sufficient account
of all observed damage. Neither this inventory nor the known-motion benchmarks
establish that generated-video motion itself is correct.

## Next experiment and acceptance

The first [controlled missing-limb trial](missing-limb-experiment.md) is now
complete: fox walk/run improve by 59%/36% in the hidden interval, while the
biped and fully unseen limbs cause abstention. This is a single-pass diagnostic;
shared refinement/contact integration remains the next test. Production solver
defaults are unchanged.

Before another generated asset, establish whether trusted reference motion is
available on the active Salvage character and verify it before calling it truth.
Run controlled observation-hiding tests on that reference when available. If it
is unavailable, explicitly record the gap and use the existing known-animation
harness as supporting evidence, without switching the user's active target:

1. Freeze the target's verified reference when available, alongside fox walk/run
   and the biped reference controls. Record baseline vertex/joint error and current gates.
2. Hide one limb's observations in a copied cache, with explicit rejection masks.
   Measure the baseline solver's error in that limb and the visible body.
3. Compare a constrained motion prior with the unchanged baseline on exactly
   those observations. Treat gait phase as action dependent: a run can bound,
   so universal half-cycle mirroring is not valid.
4. Retain a solver change only if hidden-limb motion improves against truth
   without degrading visible motion or deformation/contact checks. Keep the
   original observation policy as a control; previous mask-only changes regressed
   fox fidelity.
5. Test a retained change on the saved Salvage/goat/raccoon cases, then reimport
   and review actual exports. Skin/rig repairs require separate fixed-motion
   tests; motion improvement cannot approve bad skinning.

This first slice measures evidence and sets up a controlled comparison. It does
not implement the new motion prior, automatically repair a rig, or claim better
animations yet. No generation, tracking request or remote GPU run was submitted.

Validation includes missing far-side evidence despite good near-side coverage,
descendant regions, boundary gaps, rejected/invalid observations, unknown legacy
provenance, malformed caches and local CLI routing.

## Current update — cyclic completion

The [2026-09-11 completion trial](salvage-cyclic-completion.md) supersedes the
earlier statement that no motion prior is implemented. `complete-cyclic` now
provides opt-in cyclic gap/hidden-limb completion with boundary anchoring and
abstention. Numerical controls improve; the original Salvage source export still
has an incorrect donor arm pose and deformation failures, including a far-leg
strain regression. Neither completion nor the failed full-exemplar prior is a
shared default. Next isolate the visible arm's 3D recovery before propagation.

## Current update — direct 3D run and fresh rig

The [direct-run experiment](salvage-direct-run.md) now bypasses reconstruction
entirely for the standard run. Arms and coordination read substantially better,
but fresh automatic skinning plus one anatomical correction did not qualify the
original surface. Freeze the direct motion and investigate crotch/leg deformation;
do not repeat missing-motion or video-fitting work to repair this binding failure.
