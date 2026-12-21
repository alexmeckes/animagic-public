# Salvage walk: missed arm/body intersection

**Confirmed user-reported intersection. No replacement candidate accepted.**
The prior zero-intrusion result applied to an incomplete torso envelope and distal
vertex subset. It did not establish clearance against the actual character.

Active target remains the Salvage deckhand's existing AI walk, video reconstruction
path, with saved SkinTokens rig and the retained crotch patch. No GPU/fal/video or
new skinning call ran. Work used local CPU fits and Blender geometry/rendering.
The immutable reviewed motion is `salvage_walk_reattach_arms/candidate.npz`; this
new collision finding rejects its contact/deformation quality despite improved
hand-image agreement. Earlier numerical reports remain unchanged as evidence of
the inadequate test. User feedback: “the arm kind of intersects with the body at
a small point.” No acceptance inferred. Reviewer: Codex agent, 2026-09-13.

## Diagnosis and coverage

The old body hull used vertices dominated by Hip,Waist,Spine01,Spine02. Parts of
the overalls are dominated by thigh bones and were omitted. The old arm sample also
excluded the proximal forearm. Checking those samples against that hull returned
zero while the forearm/hand intersected actual overalls triangles.

The new audit freezes arm/body triangle regions and tests the posed mesh with
Blender BVHTree overlap. Arm faces have at least two vertices dominated by the
appropriate upperarm/forearm/hand. Body faces are the other faces whose rest center
Z lies between.18and.65rig units. Shared/coincident vertices, grouped at1e−6, are
excluded to avoid reporting ordinary attachment edges. Forearm/hand faces and
upperarm faces are reported separately. This is explicit scoped coverage, not
proof that other mesh regions or enclosed-without-crossing surfaces are clear.
See [Blender BVHTree API](https://docs.blender.org/api/main/mathutils.bvhtree.html).

At253local-SLERP/linear-root/FKsamples, the baseline has forearm/hand crossings in
212/253near-side samples and253/253far-side samples. These counts include hidden
contacts; a small visible intersection can represent many crossing triangles.
There are25211near and20659far triangle-pair samples. These are not penetration
depths or counts of distinct visible defects. `contact-closeup.jpg` marks the near
arm/overalls contact on four source-camera renders without changing aspect ratio.

## Bounded tests, retained failures

All tests preserve the rig,skin,head,torso,pelvis,legs and feet. No trial is promoted.
Directories under `experiments/out/`:

1. `salvage_walk_arm_intersection`:400step fit of only extra outward abduction,
   with expanded body convex hull and distal upperarm/forearm/hand samples. It
   demands about20–25°extra abduction and retains a high clearance loss because the
   convex envelope overconstrains the shoulder attachment. Rejected as a correction.
2. `salvage_walk_arm_surface_clearance`: bounded exact-triangle feasibility search,
   0..24°in2°brackets, three bisections,1°margin and conservative smoothing. Rest
   triangle-center distance>.10 separates distant contact from local attachment.
   It reaches25°includingmargin and leaves744nonlocal key triangle-pair crossings.
   Rejected; pure abduction cannot meet the whole-arm constraints in this budget.
3. `salvage_walk_full_body_clearance`:500step refit of arm swing,abduction and elbow
   using the expanded body envelope and all forearm/hand vertices. Source hand
   observations and exclusions unchanged; initialized from the prior arm fit.
   This clears the near forearm/hand at all253auditedsamples, but far contacts
   remain in41samples(maximum6pairs;125pair-samples). Upperarm/shoulder crossings
   also remain. Near excluded source error worsens7.02→66.00px; far41.89→139.88px.
   Mean abduction becomes37.3°near/30.8°far. Rejected for major fidelity regression.
4. `salvage_walk_distal_clearance`: exact-triangle feasibility search limited to
   forearm/hand faces, with no rest-distance exclusion. Same bounded angle bracket,
   margin and smoothing. Still reaches25°and leaves328key triangle-pair crossings.
   Rejected. Excluding local upperarm folds does not make outward-only correction
   sufficient. No further parameter sweep.

The third test is rendered as an explicit rejected comparison: it demonstrates
why clearing an envelope cannot alone accept motion. This trial's head and boot
surfaces match the baseline exactly at253samples; minimum foot heights stay
−.0002627/−.0002727rig units. Deformation improves in aggregate (minimum arm edge
ratio.0263→.2240), which does not excuse its source/action change or remaining
crossings. The other tests stopped on geometric/fidelity failure before rendering.
A generated-script parenthesis error in trial3 was fixed before its first run;
there was no candidate or protocol from the failed parse.

## Artifacts and review

Diagnosis: `salvage_walk_arm_intersection/baseline-triangle-intersections.json`,
`regions.npz`, `contact-closeup.jpg`. Full-body test: `metrics.json`,
`subframe-preservation.json`, `triangle-audit.json`, `render-audit.json`,
`comparison.mp4`, `other-view.mp4`, and half-speed versions. Every directory has
its frozen input protocol and hash-bound review record. Diagnostic body/arm
regions remain binding-derived and should be checked against surface anatomy.

Agent visual review: original contact closeups and rejected-test source/alternate
phase sheets. Videos are generated/decoded for review; no continuous-playback or
engine claim. No loop/ending qualification or animated export. Overall status:
rejected for delivery; earlier baseline kept as the regression, not called fixed.

## Learning and next evidence

Do not use semantic bone selection as complete collision coverage: a surface's
strongest influence does not tell us which visible body part it occupies. Record
coverage and test actual surfaces, both sides and interpolation, before passing
contact review. Distinguish shoulder skin folds from forearm/body passage.

Current constraints conflict: reliable clearance with this binding and restricted
arm model sacrifices source fidelity, while pixel matching alone permits hidden
penetration. The next substantive repair needs a body/arm correspondence and
binding review across connected surfaces, followed by joint contact-aware motion
recovery. More convex penalties or repeated outward nudges are not justified by
these results. No shared solver defaults or GPU stage were changed in this task.
