# Phase-limited opening reference

The optional `opening_pose` MoCapAnything configuration pins a known reference
pose and its image, source video, rig, and opening interval. It runs after
`recover`, before `recover_review` and skeletal export. It is a reference prior,
not a better neural predictor or a universal upright correction.

Use it only when the source has a reviewed, nearly static opening that matches
the supplied pose and heading. The reference NPZ contains `R[J,3,3]` global
rotation deltas in the pipeline's rig convention, `root[3]`, and `bone_names` in
exact rig order. The pinned image makes the intended pose reviewable. It may be
non-neutral; world-up identity is never assumed by the implementation.

The opening is anchored through `hold_until`. A quintic weight releases each
reference orientation and root position toward the recovered animation by
`release_end`. FK rebuilds all joint positions with fixed bone lengths. The
optional `other_release_end` releases root travel and bones outside
`posture_bones` earlier, to reduce suppression of source stepping. This still
changes joint positions through the shared hierarchy: it is not contact IK.
Every motion key at and after `release_end` is preserved exactly. The source
must actually support the declared hold; no automatic phase detector is supplied.

Checks are separate:

- The opening stage measures global orientation distance to the reference for
  every declared posture bone through `check_until`; a failing result withholds
  workflow approval. It does not represent pure pitch or lateral lean.
- Post-export quality compares all ordered triangle corners of the reimported
  mesh, including available subframes in the same interval, against the reference.
  The current surface tolerance is 0.5% of rig diagonal. Missing temporal or
  complete corner coverage fails. Seam vertex splits are allowed; this does not
  establish rig/weight correspondence.
- Shared source visibility, floor, intersection, acceleration, roundtrip and
  ending checks still apply. A reference-perfect opening can damage the first
  step; per-phase source error and two-view mesh review are required.

`check-motion` reruns the exported opening gate from the saved configuration.
Source, reference, profile, code and output changes invalidate dependent reviews.
The stage is optional; profiles remain character/action-specific. Opening success
alone does not qualify the rest of a rejected animation.

See [the Salvage opening trial](reviews/salvage-opening-reference.md) for the
retained failures and the scope of the current result.
