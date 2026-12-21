# Root and contact recovery after inference

MoCapAnything's custom-rig decode is root-relative: it places the inferred pose
at the rest hip position. It does not recover world travel or landing support.
An optional `recover` stage now estimates root translation and bounded local-pose
corrections using explicit source observations and support intervals.

The order is:

```text
source/preflight -> features -> predict -> decode
    -> recover -> recover_review -> skeletal export -> shared quality/review gates
```

The separate `recover_review` stage means an overlay/rendering failure can be
retried without repeating a completed numerical solve. Inference, recovery,
review and export have separate immutable attempts and checked cache contracts.
The manifest records which stages reused their saved outputs and whether model
inference or contact recovery actually ran.

## Using the stage

The main environment needs the optional `recovery` dependencies (Torch, OpenCV
and Pillow). The GPU prediction environment stays separate. Add the following
to the existing MoCapAnything configuration:

```json
{"contact_recovery": "/path/to/contact-profile.json"}
```

Keep the other required runtime fields. Run the normal `animagic concept` route
with the source video, one-shot intent, and the matching measurement profile.
The existing checked Salvage example is
`experiments/out/salvage_contact_recovery/mocap.json`; its contact profile uses
bounded recovery without the rejected broadside-hand follow-up.

Before inference, the pipeline validates the pinned source/rig/camera, local
dependencies, profile duration, native image resolution, point names, surface
indices and support intervals. Invalid evidence stops the run. Changing the
recovery profile reuses compatible prediction/decode outputs and invalidates
recovery downstream. `--from-stage recover_review` retries the visual review;
`--from-stage recover` deliberately recomputes the fit.

The strict `RecoveryProfile` schema lives in `animagic/contact_recovery.py`.
It contains:

- Rig SHA-256 and pinned `{path, sha256}` source/camera files; camera view.
- Output frame count/FPS, named vertex regions, and optional `settled_from` frame.
- Observations: `frame`, `point` (bone name or surface region), native-pixel `uv`,
  `sigma_px`, and `split` (`fit` or `heldout`). Only fit rows enter optimization.
- Supports: `region`, inclusive `start`/`end`, height `tolerance`, optional
  `stationary`, and optional `flat`. Timing and identities are declared evidence
  or priors, not automatically discovered by this stage.
- `floor_z`, named joint correction limits, spline spacing, optimizer budget and
  explicit assumptions. Correction limits are not anatomical joint limits.

Current constraints use the prepared rig's coordinate units. This implementation
requires an identity armature-world transform. Regularization scales and support
regions need qualification for different asset scales/anatomies; there is no
universal fall preset. Unlisted local-joint rotations remain as inferred.

## Solve and limitations

Local rotations are resampled with SLERP to the requested source timeline. A
smooth B-spline correction field adjusts selected joints and root translation.
The fitted local rotations multiply the inferred local rotations. This preserves
the underlying action instead of fitting unconstrained absolute spine rotations,
which caused the earlier backward-reaching failure.

The loss uses source-point residuals, full-mesh floor penetration, declared
support heights, small pose changes and smooth corrections. Optional stationary
supports penalize material-region travel. The best measured training objective
on the bounded optimizer trajectory is retained; held-out labels never select a
checkpoint. Independent quality gates can still reject that selection.

The per-axis tanh parameterization bounds each rotation-vector component by the
specified limit divided by sqrt(3); its total angle is therefore bounded too.
This is conservative and can saturate. A tested isotropic-bound/looser-head bundle
regressed the known control and was discarded, rather than adopted by default.

A declared settled ending holds the inferred baseline pose from `settled_from`
and ties the correction curve's final controls. This imposes the reviewed ending;
it does not demonstrate automatic stop detection. Residual jitter elsewhere in
the inferred motion can remain despite smooth corrections.

Optional `flat` support limits the supported region's vertical thickness using
its rest geometry's thin axis. This catches fingertip-only contact, but cannot
identify palm versus back-of-hand or establish a physically correct contact.
The Salvage follow-up made palm regions flatter while worsening source agreement;
`flat` stays off by default and is not selected in the retained fall recipe.

This stage does not change SkinTokens weights, solve mesh self-intersection,
simulate dynamics, infer unseen limb truth, or approve its own export. The shared
export checks still measure actual reimported keys/subframes, source visibility,
coverage, deformation and ending. Source cameras, landmark identities and support
phases currently require checked prework; automatic extraction remains unfinished.

See [the control and fall review](reviews/salvage-contact-recovery.md) for the
retained improvement, failed alternatives and limits on generalization.
