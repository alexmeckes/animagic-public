# Spider: stabilize front-leg bends

The user rejected the front-leg wobble in `game-walk/clearance-body-stride/`.
The new candidate is `experiments/out/spider_walk_v2/game-walk/stable-front-bends/`.
The prior clip and its hash-bound feedback remain preserved. Passing contact,
collision and strain checks did not establish that its knee motion looked good.

## Cause and bounded correction

The contact solve had spare joint rotation available after fitting each foot.
It used that freedom to swivel the front knees while avoiding nearby legs. In
a body-local bend reference, the worst front knee rotated through a 30.44-degree
range, and the opposite front-adjacent knee through 31.85 degrees. Toe error and
skin strain did not expose that distracting articulation.

One 450-iteration fit constrains each front knee to a consistent bend direction:
take its prior mean pole in the moving body frame, project that pole perpendicular
to the hip-to-ankle axis, and penalize sideways knee excursion. The four front
chains can adjust; torso movement, root translation, four rear chains, stance
timing and sole targets remain exactly fixed. Existing capsule clearance and
actual-surface strain constraints remain active. No mesh, rig or weight edits,
tracking, generation or inference job ran.

This is an agent-authored articulation prior, not a recovered observation or a
general spider anatomical model. The fit took approximately 82 seconds locally.

## Results

| Front chain | Prior swivel range | New swivel range |
| --- | ---: | ---: |
| Negative-X front | 30.44° | 2.17° |
| Negative-X front-adjacent | 11.06° | 0.31° |
| Positive-X front | 12.02° | 0.65° |
| Positive-X front-adjacent | 31.85° | 0.33° |

Root translation, torso angles and rear local angles are unchanged numerically.
The actual GLB still contains one skin, 43 bones, one animation and no morphs.
Blender reimport and Godot imported skin pass parity checks at 221 native and
between-key times (120 fps). All sampled leg-pair triangle crossings remain zero.

Contact, floor, loop and skin-strain gates also pass. Maximum stance drift is
0.000353 units; p95 stance slip is 0.005617 units/s. Surface edge ratio p99/max
is 1.069/1.451. The loop velocity difference remains 0.065745 units/s. The whole
surface still slightly penetrates the authored floor, to -0.003342 units (more
than the prior -0.001933); it stays within the declared -0.008 trial bound.

Cycle length remains 1.833333 seconds and matched game speed remains
0.187534 units/s at this asset scale. Scale speed with character scale and playback
rate. Three complete cycles of actual Godot rendering are saved for review.

## Review and limitations

The review covers opposing-view pose sheets, actual engine cycle and boundary
sheets, and before/after and skeleton-overlay samples. Normal-speed continuous
visual acceptance and user acceptance remain separate and unset. Sampled triangle
tests exclude shared welded vertices and do not establish continuous collision
freedom or torso containment. Terrain, turns and transition blending are untested.

Deliverables in the selected folder include `spider-before-after.gif` / `.mp4`,
the single-character `spider-game-walk.gif` / `.mp4`, actual GLB and Blender files,
the standalone Godot preview and `spider-walk-game-test.zip`.

The workflow lesson is to control bend direction as well as foot position during
assisted finishing. Measure knee swivel separately from toe motion, preserve
accepted body animation, and test the actual mesh after introducing a pole prior.
This remains a case-specific finishing result, not a promoted automatic default.
