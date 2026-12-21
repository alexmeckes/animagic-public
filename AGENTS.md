# Working on animation quality

For coherent motion with localized remaining defects, use the
[agent-assisted finishing policy](docs/agent-assisted-finishing.md): a bounded
agent correction pass on the existing rig before further tracking research.
The goal is a useful verified asset; zero manual corrections is not a delivery
requirement. Record assisted edits and retain the original candidate.

Before changing generation, tracking, motion recovery, rigging, skinning, cleanup,
or delivery, read [the animation workflow](docs/animation-workflow.md). It is the
current process; experiment reports describe evidence, not universal defaults.
Start with the concise [current workflow contract](docs/locked-animation-workflow.md)
for anatomy routing, stage order and what remains experimental.

For human or humanoid AI-video-to-game-animation work, start from the
user-endorsed [human-first workflow](docs/human-first-game-animation.md).
For nonhuman articulated characters, use the animal branch in the
[current workflow contract](docs/locked-animation-workflow.md), keeping the
boar video-only route as the selected reference and mesh-input as a diagnostic
branch. Preserve saved outputs; route selection does not waive contact/skin gates.

- Declare the motion path: standard-action direct retargeting or novel-motion
  video reconstruction. Record which rigging method and GPU services actually ran;
  a direct-transfer success does not validate SkinTokens or video reconstruction.
- Keep the character and action selected by the user as the active target.
  Benchmarks support that work; they do not replace it.
- Start or update an animation review record using
  [the template](docs/templates/animation-review.md). Reuse existing evidence;
  do not restart a completed stage merely because a new task begins.
- For bone-driven deliverables, follow the
  [skeletal delivery checks](docs/skeletal-delivery.md): declare representation,
  test difficult poses on the actual target rig early, and keep the dense motion
  as a frozen reference. A morph preview does not complete skeletal transfer.
- Evaluate motion fidelity and local deformation separately. Lower surface error
  cannot waive a damaged paw, hand or joint transition. Preserve the best available
  diagnostic without calling it qualified when required checks still fail.
- Verify the actual skeletal export in the target engine at time zero, native
  keys and intervening times. Label headless evaluation and rendered playback
  separately. Show the actual exported character and its driving joint hierarchy;
  never substitute a dense preview when describing a bone-driven result.
- Diagnose the failing layer before changing it. Review whole-body skeleton
  motion before optimizing skin around that motion. For skin repairs, freeze
  motion and comparison regions and test separate challenge poses.
- Label observed evidence, inferred priors and unknowns separately. Select
  constraints for the intended action and anatomy; Salvage running constants
  are experimental, not shared defaults.
- Compare an immutable baseline and one bounded hypothesis at a time. Record
  fidelity regressions, missing coverage and unsuccessful trials. Additional
  runs need new evidence or a changed hypothesis; never sweep until a score passes.
- `summary.technical_status` describes numeric checks. Final `summary.status`
  and `summary.export` also require current hash-bound workflow reviews. Record
  visual/action review separately, with artifact hashes, reviewer identity and limitations. Preserve explicit user rejection; rerunning
  checks cannot approve the same rejected motion.
- Follow existing user authorization and preferences. Review records do not
  create a new permission requirement; inspect and record evidence autonomously
  within scope. Never attribute acceptance to the user unless they gave it.
- Before promoting solver defaults, require held-out known-motion evidence and
  saved-case regressions. A nicer single-character preview is not generalization.
- Refresh the review record and relevant workflow links at handoff. Do not claim
  motion, skin, loop, engine or generalization checks that were not performed.

## TypeSafe

Use the installed [TypeSafe skill](.agents/skills/typesafe-ai/SKILL.md) when
working on AI judgment, intent routing, evidence interpretation or workflow
selection in this project, as requested by the user. Read its live docs before
integrating. See [the project assessment](docs/typesafe-assessment.md).
Keep geometry, numeric gates, artifact validation and persistent rejection in
code; TypeSafe judgments do not establish visual correctness or user acceptance.
