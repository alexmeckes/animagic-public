# Animal workflow runner: stage provenance and safe resume

`python -m animagic.animal_runner` is a small execution shell for animal
AI-video-to-skeletal-animation cases. A JSON recipe declares ordered stages,
their file inputs and outputs, and whether each stage is an executable command,
an existing external result, or a review. The runner hashes the declared files
and stage definition into `animal-workflow-run.json` inside the case directory.
An unchanged successful command resumes without running again. If an input
changes while its old output remains, it **blocks** rather than overwriting that
candidate. Keep old candidates; choose a new output path or case directory for
a changed hypothesis. Downstream receipts also include each dependency's
signature and origin, so a changed upstream protocol invalidates reviews even
when the exported bytes happen to stay identical. A case receipt belongs to one
recipe path; use a new case directory for a different recipe.

Use the saved boar case as a read-only-to-compute snapshot:

```sh
.venv/bin/python -m animagic.animal_runner \
  experiments/animal_workflow/boar_saved_case.json status
.venv/bin/python -m animagic.animal_runner \
  experiments/animal_workflow/boar_saved_case.json run
```

The separate [mesh-input diagnostic recipe](../experiments/animal_workflow/boar_mesh_input_diagnostic.json)
imports the controlled ActionMesh Video+3D branch, its independent joint fit,
distinct skeletal export and Godot comparison. Its imported stages are also
hash-bound; the four review stages remain `needs_review`. Run it with the same
`status` or `run` command and that JSON path. See the
[A/B review](reviews/boar-actionmesh-mesh-input-ab.md) before choosing a route.

The `run` command only hashes the already saved boar files; every boar stage is
declared `external`, so it starts **no model, video, SkinTokens, ActionMesh, or
Godot job**. Its receipt says `origin: imported`. The boar recipe records the
actual source, SkinTokens rig, video-only ActionMesh recovery, original-mesh
transfer, bone fit, skeletal export, derived cycle, and actual Godot playback.
Separate motion, deformation, contact, and game-loop reviews remain
`needs_review` until someone checks current evidence. In particular, an
imported Godot parity file does not establish planted hoof contact. The contact
review also hashes the [source-floor audit](reviews/boar-source-floor-and-belt.md)
and source review, so changed ground assumptions invalidate that decision.

For a future case, use a `command` stage with an `argv` array (no shell) and
declared file `inputs` and `outputs`. `@python` as the first argument selects
the current Python interpreter. Include the script and configuration files in
`inputs` so changes invalidate the receipt. Commands run from the repository
root, and output is saved to `animal-workflow-logs/<stage>.log` in the case
directory. A command must own cleanup of any GPU pod or external job it starts;
the runner does not manage that service lifecycle. Use `external` for a
previously completed or human-operated stage. Importing a stage records current
bytes, **not the historical command, model version, cost, or proof of
reproducibility**.

The [configurable SkinTokens joint fit](animal-skin-fit.md) can be a future
`command` stage once a case has a reviewed, original-topology dense target.
Declare its rig, dense target, original vertices, profile JSON and
`animagic/animal_skin_fit.py` as inputs; declare `motion.npz`, `evaluated.npz`
and `metrics.json` in a new output directory. The fit's contact status remains
unevaluated, so follow it with separate motion, deformation and contact reviews.

Review stages name a `subject` file (normally the actual GLB) and evidence
`inputs`. They are never accepted by file presence. After inspecting an asset,
record the reviewer and a concrete reason:

```sh
.venv/bin/python -m animagic.animal_runner \
  experiments/animal_workflow/boar_saved_case.json review contact_review \
  needs_review --reviewer "reviewer name" \
  --reason "Hoof planting still requires a source-and-engine check"
```

An accepted review becomes stale if its evidence changes. A rejection remains
attached to the same subject asset hash even after measurements or the recipe
change; a later acceptance cannot erase it. This runner records review evidence
but does not grant user visual acceptance. Keep the established
[`animation workflow`](animation-workflow.md),
[`skeletal delivery checks`](skeletal-delivery.md), and
[`agent-assisted finishing policy`](agent-assisted-finishing.md) as the quality
process. `ready` in this receipt means the declared stage contract is present,
not that the animation is good.

The boar scripts still contain boar-specific anatomy, fixed frame-zero
correspondence, thresholds, and output paths. This runner itself does **not**
implement generalized animal transfer, contact inference, joint optimization,
ActionMesh Video+3D, or a one-command new-animal pipeline. The separate
profile-driven joint fitter reproduces the boar stage, but its behavior on a
fresh animal is untested. The saved-case snapshot gives
us an honest reference for comparing them without rerunning paid GPU stages or
erasing the current best export. See the
[`boar repeatability review`](reviews/boar-walk-repeatability.md) for its
measured defects and qualification limits.
