# Front-paw bend: orientation limit diagnostic

User feedback on the original-mesh transfer: “the front paw on the mesh bends a
bit too much on the end.” The largest measured defect is just after landing,
frames20–22 (3.33–3.67s), rather than the final frame. A clarification was requested
about the intended interval; no interval-specific user answer was available when
this diagnostic was recorded.

The frozen dense result has front-left paw rotation of approximately76 degrees
at frame20, versus approximately76 degrees on the corresponding recovered surface
patch. The transfer largely carries that error through. Relative to a fitted
lower-foreleg patch, flexion reaches81,105 and73 degrees at frames20,21,22.
These are inferred surface rotations, not anatomical joint measurements.

One CPU test limits positive front-paw rotation relative to its forearm using a
smooth35–55-degree onset and45-degree cap. These are a stylized prior, not known
canine joint limits. Rigid paw cores keep their original centers while a20-step
local ARAP fit adjusts the ankle connection. Both front paws are evaluated across
the entire clip; the torso, hind limbs and tail are untouched. No GPU, SkinTokens,
TypeSafe, new source generation, bone rig or temporal smoothing was used.

The bend drops to approximately45 degrees against the **frozen** forearm reference.
The live collar can also deform, so this metric is not an independent articulated
joint-limit validation. Eight frames change:8,9,10,11,14,20,21,22. The other23
frames, including the final standing pose, are exact copies of the baseline.

The test is **not promoted**. It reduces the curled-under appearance but leaves a
sharper wrist crease, and maximum displacement is8.59% of character height,
exceeding the predeclared8% bound. Paw centers and protected vertices remain exact;
rigid-transform and feasible20-degree flexion controls are unchanged. Aggregate
collar strain passes its bound while worsening locally, illustrating why that
metric alone cannot qualify the result.

A geometric feasibility calculation also considered rotating about the inferred
wrist instead of fixing the paw center. At frame21 this would move paw vertices
up to15.47% of character height and its center9.42%; it was not run as a new fitted
candidate. This does not establish that all articulated fits are infeasible.

Inspect `experiments/out/dog_actionmesh_hurdle_front_paw_bend/ending-comparison.gif`
for the baseline and diagnostic. All changed poses were inspected from side,
opposite and quarter views; unchanged poses inherit exact baseline geometry.
The diagnostic GLB reimport passes31 native plus30 midpoint timestamps and keeps
the texture bytes, but remains a rejected repair. The original transfer is retained,
with the user's front-paw criticism recorded rather than treated as approval.

The next repair should fit paw orientation, wrist attachment and lower-leg motion
together against source evidence. A rigid foot, fixed center and independently
frozen foreleg can impose incompatible geometry. Do not weaken the failed bound
or promote this angle cap as a universal animation default.
