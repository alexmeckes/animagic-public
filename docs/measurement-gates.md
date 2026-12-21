# Shared surface measurement and rejection gates

The shared export quality stage now measures declared triangle intersections and
checked visible surface observations. This is enabled in `check_export`, used by
both concept generation and `check-motion`, including the MoCapAnything route.
It does not run the experimental arm repair solver or change recovered motion.

```sh
animagic concept CHARACTER 'natural fall' --motion mocapanything \
  --source-video /path/to/fall.mp4 --mocap-config /path/to/mocap.json \
  --measurement-profile /path/to/measurements.json --playback one-shot

# Reuses the saved measurement profile; reruns measurements on the current export.
animagic check-motion /path/to/concept
```

A missing or invalid profile now leaves both gates failed/unavailable and withholds
`approved_export`. Older concepts need applicable evidence before their exports
can become numerically eligible. A direct 3D retargeting case without source video
needs appropriate source-motion review; these visible-image gates do not certify
its 3D correspondence. Semantic, visual and engine reviews remain separate.

## What is measured

- Blender reimports each selected GLB/Alembic and evaluates keys plus fractional
  frames using the exported animation's interpolation. The default profile uses
  four samples per key interval: 64 keys produce 253 samples. No vertex lerp is
  substituted for skeletal interpolation. Dense keys must match the ordinary
  reimport bake before semantic face identities are used.
- Complete triangles in explicit surface-region pairs are tested using Blender's
  triangle BVHs. Rest-coincident adjacency is excluded, including split seams.
  Zero nonadjacent crossings is the gate. The report retains offending pairs and
  times, coverage per region pair, and limitations. An arm/body profile does not
  check legs, within-region folding, containment, thickness, minimum clearance or
  continuous-time collisions. Character profiles must declare relevant coverage.
- A full opaque-scene depth raster measures the visible centroid and pixel count
  of each observed region. Unlabelled body triangles still occlude labelled hands.
  A missing observation fails; it is not removed from the denominator or given a
  zero error. Camera-near-plane crossings fail as unsupported rather than being
  silently clipped away.
- Fit and held-out evidence is reported separately. Each supplied observation has
  a pinned pixel radius. Both splits need observations for a source gate pass.
  Unobserved regions and hidden depth remain unknown; a 2D pass is not 3D recovery.
- An optional baseline must be a cache at identical dense times and topology.
  Reports include newly missing observations and errors on common-visible rows.
  New visibility loss or worse common-visible mean error rejects the comparison,
  even if the candidate remains inside its absolute pixel tolerance.

These are acceptance measurements, not objectives for optimizing a repair. The
local contact solver, upright walk priors and frozen-body arm fitter remain
experimental. Fall motion is allowed to rotate the torso and use hand/body support.
The older inferred floor/sole checks are still diagnostic; there is no automatic
fall-phase or body-support classifier.

## Evidence contract

`animagic/measurements.py:MeasurementProfile` is the strict version-1 schema. Its
JSON schema can be obtained from `MeasurementProfile.model_json_schema()`.
Unknown keys, nonfinite values, empty/overlapping collision pairs, duplicate
observations, out-of-range faces/times, and changed pinned files fail validation.

Required fields are `rig_sha256`, `frames`, `fps`, `regions` (names to explicit
triangle indices), `collision_pairs`, `region_provenance`,
`observation_provenance`, and `assumptions`. Optional controls include `substeps`
(default 4), `raster_scale` (default 2) and `min_visible_pixels` (default 1).

For image evidence, provide `source` and `camera` as `{path, sha256}` pinned files,
`camera_view` selecting the camera JSON entry, and `observations` containing:

```json
{"seconds": 0.625, "region": "left_hand", "uv": [640, 520],
 "split": "heldout", "radius_px": 18}
```

Coordinates are native source pixels; no implicit crop correction is performed.
The closest actual dense sample is used and its timestamp error is reported.
Paths resolve relative to the profile. The source hash must match the concept's
source video when supplied. Regions refer to the pinned rig's triangle order.
Ordered-corner roundtrip validation supports export seam splits, but does not
bypass the separate rig/weight correspondence failure.

Annotations and semantic face regions must currently be supplied and reviewed.
This implementation does not automatically detect, annotate or calibrate new
videos. Approximate palm landmarks need appropriate uncertainty and cannot be
represented as exact rendered centroids. Preserve their provenance.

The bundled C++ depth raster is compiled with a local `c++` compiler into a
source-hashed temporary cache; it no longer relies on an experiment's binary.
A missing compiler or unsupported geometry fails the source measurement gate.

## Saved review behavior

The profile path persists in the concept manifest. Local rechecks reuse it and
revoke old summary approval before inspecting the current files. The profile,
source, camera, optional baseline, implementation files, quality report and
measurement reports enter the workflow evidence fingerprint. Changed evidence
invalidates old reviews; an explicit rejection remains attached to the artifact.

The [integration and fall review](reviews/salvage-measured-fall.md) records the
known-motion controls, saved walk regressions, actual exported subframe fixture,
and one fresh local-GPU fall run. Passing those integration checks establishes
that the measurements run and reject these failures. It does not establish a
successful fall or generalized automatic repair.
