# Salvage game-action suite

User requested a full walk-cycle, run, jump-in-place and use-object test. Keep the
original Salvage conditioned SkinTokens rig and the human AI video / SAM-Body4D
route used in this conversation. A direct authored/Mixamo action is a separate
control, not a substitute for this reconstruction test. No new SkinTokens run.

The frozen action contracts, prompts and diagnostic gates are in
`profiles/suites/salvage-game-actions.json`. Default locomotion is in-place loops;
default interaction is one button press on a waist-high console. Optional user
questions were sent; defaults were stated before generation. A console-specific
starting reference is being prepared so the contact object exists before motion.

One fresh source per action, reviewed before a full clip-camera SAM run. Sources
that fail their action or visibility contract do not proceed automatically. Keep
native cadence, raw recovery, initial transfer and any later packaging separate.
Walk/run require repeatable alternating phases and continuous loop seams; jump
requires one non-turning two-foot flight/landing; use requires a visible reach,
contact and return with planted feet. Standing holds must not be added to loops.

Use existing loop/contact measurements and actual game-engine import/playback
when an action reaches export. Report normalized seam position/rotation/velocity,
left/right foot support, angular spikes, root drift and skin/contact observations.
Use-object needs a registered target prop: a hand reaching empty space is not
accepted interaction. The rig has single hand bones; no finger animation claim.

Latest forearm roll continuity is opt-in after diagnosis; preserve initial output
and do not reuse rejected temporal arm-fitting settings. The per-case opening
smoother and old jump flight intervals are not generic defaults. Review source
phases for each new clip. No GPU job before a source hash-bound acceptance review.
At most one inference per accepted source, 30-minute cap per case, sequentially
on the existing A100, with stop in finally. Share runtime bootstrap if possible.

Current stage: full four-action test completed, including combined GLB import and
actual Godot playback. Quality failures are retained; no production/default promotion.

## Source results and GPU startup recovery

All four sources passed diagnostic source review. Walk/run have repeated steady
strides after their lead-ins. Jump has one visible non-turning flight and settled
ending. Use has a reach, approximately one-second press/hold and return. A built-in
imagegen edit created the fixed console reference, saved at
`experiments/out/sam_body4d/suite-reference/console.png`; its prompt is retained
in the generation conversation and action video prompt in the suite profile.
Each case has source-media, input, source-review and visual contact/stride sheets.
Source-ground geometry is not calibrated; the mat's edges vary in generated clips.

The first shared GPU session completed bootstrap but received HTTP502 submitting
the smoke job. It stopped after179.65seconds, before inference. That attempt is
preserved as `game-suite-session-startup-rejected/`. The retry changes transport
reliability only: job tokens, successful job-list readback after uncertain POST,
and a token-specific process lock avoid duplicate concurrent jobs. No model or
source changes. The retry completed smoke and started walk recovery.

The game-packaging protocol is frozen separately before recovery review in
`experiments/out/salvage_sam_game_suite/packaging-protocol.json`: original mapping,
explicit horizontal in-place conversion, fixed bounded axial-roll continuity,
unilateral floor lift, deterministic repeat selection and fixed interaction prop.
Loop boundaries come from a reviewed steady interval with period bounds; original
boundary mismatch remains reported before appending the start pose at duration.
Two cycle controls and three twist controls pass. The cycle control caught a
forward/backward derivative timestamp mismatch; centered comparisons now select
the full30-frame test cycle, rejecting a static hold.

Known-run export plumbing is being tested independently in the suite's `control/`
folder. The Blender render wrapper initially imported an unused SciPy dependency;
it now performs the same NumPy skin evaluation locally. No reconstruction or
animation changes were made to resolve that renderer dependency.

## Export control caught a real timing mismatch

The known-run control initially showed0.1483 target-unit surface mismatch in
Godot. Its GLB keys began at1/24second instead of0; the runtime sampler correctly
started at0. Export now explicitly uses `export_anim_slide_to_zero=True`, with
all skin influences preserved. Re-exporting the same baked control, without
rerendering or inference, reduces key surface error to3.77e-5units and passes
roundtrip. The rejected time-offset asset and engine evidence remain in
`control/rejected-time-offset/`. This export fix applies to the suite renderer
and combined export; it does not change motion or inference defaults.

The control itself still fails available floor and arm/body crossing gates.
Godot half-frame minimum floor Z is-0.00641. Complete-triangle arm/body region
checks flag crossings throughout the existing known action. Keep these warnings
as an inherited motion/rig control; do not attribute every new action's crossing
warning to SAM. These checks exclude shared rest-coincident vertices but do not
classify artistic folds, volume containment or within-region intersections.

## Walk first result

Walk recovery completed145/145 frames with constant2000.69px focal length, five
amodal segmentation calls and zero RGB completion calls. Raw camera translation
still jumps by up to0.1606units. Two-view human review retains the alternating
walk; transfer is diagnostic and specifically uses the declared in-place game
conversion. It does not qualify the raw world trajectory.

The fixed selector chooses frames89–120, a31-frame stride. Original boundary
rotation mismatch is4.65degrees and joint distance0.00882H. In Godot, repeated
surface error is2.70e-7 and seam acceleration ratio0.519 relative to within-cycle
p95; loop/phase and export-pose checks pass. Half-frame minimum floor Z is-0.00304
(0.356%H), within the suite's penetration tolerance. However, both boots exceed
the existing0.01H contact-height tolerance in33.7% of sampled playback, violating
the source walking no-flight contract. Left/right inferred support fractions are
22.5%/55.1%. Support-speed spread remains a diagnostic virtual-belt measure,
not independently qualified no-slip. Arm/body crossing checks also flag overlaps,
as they do in the known-run control. Keep these failures; do not call the walk
production ready because the loop seam passes.

## Run first result

The recovered 145-frame clip retains the source jog after its leaning lead-in.
The fixed selector chooses frames 124–143 (19-frame stride). Original seam
rotation mismatch is 6.59 degrees, position mismatch 0.01938H, and actual Godot
seam acceleration ratio 0.676. Loop repetition, original-phase match, key-pose
export and floor penetration checks pass. Both feet have support samples and
there are airborne samples. These minimal contact conditions do not validate
flight duration or no-slip: both boots are above the contact tolerance in 65.2%
of samples. Arm/body crossing warnings remain. Sampled side and three-quarter
views show a recognizable alternating jog with bent arms and some asymmetric
hand carriage. This remains a diagnostic asset.

Sharing the GPU runtime reduced model load from 238.45 seconds for walk to
52.65 seconds for run. Run worker elapsed time was 491.84 seconds. These are
observed sequential-case timings, not a general startup performance guarantee.

The combined player will phase-match walk/run using left-foot forward extrema,
with a fixed 0.18-second crossfade. Separate combined-GLB roundtrip checks cover
all five actions, including a clearly labeled held-pose idle reference.

## Jump first result

Two-view inspection retains one crouch, vertical flight, landing and upright
return. Godot key surface error is 4.57e-5 and floor penetration is negligible.
The annotated flight interval is airborne in every sampled frame. However, the
settled left boot stays 0.00861–0.01178 target units above ground (1.01–1.38%H),
slightly exceeding the existing 0.01H contact tolerance; right clearance is
0.00187–0.00675. Thus settled two-foot contact fails even though the broad action
reads correctly. Arm/body crossing warnings remain. No settling pose was frozen
or edited to make this pass. The available contact checks now explicitly include
jump's settled interval and use's planted feet, in addition to locomotion support.

## Use first result and final suite delivery

Use retains reach/hold/retract with upright endpoints, but character adaptation
does not preserve fixed-object contact. The right hand misses the predefined
button center by 0.1167–0.1360 units during the hold (13.7–15.9%H), beyond the
0.04H combined radius/tolerance. The forearm visibly intersects the console.
Both feet meet support tolerance together in only 43.5% of samples, with sole
XY spans of 5.7–5.8%H. Do not reposition the prop onto the hand and count that as
interaction success. This identifies the need for contact-aware character
adaptation, while preserving the source gesture and the fixed target object.

All four recoveries completed. Each used a clip-wide focal estimate, amodal
segmentation (walk/run5 calls each, jump/use4 each) and zero RGB completion calls.
The shared GPU session ended with pod9863e71m70hkst EXITED after2252.76seconds.
The earlier startup-only rejected attempt is separately retained. No new
SkinTokens inference ran; this reused the original conditioned rig.

The combined asset has one mesh, one skin and five named actions: idle, walk,
run, jump and use. Idle is an explicit held opening pose. All five pass actual
Godot key-surface roundtrip checks. Walk/run repeat and meet the declared seam
checks. An18.3-second,1098-frame Godot recording covers idle→walk→run→idle→jump→
idle→use→idle, with0.18-second blends and left-foot phase alignment. It does not
validate world-speed locomotion or contacts during those blends.

The first recording exposed a startup rest-pose pop (joint step0.2959). The
player now evaluates idle before the first frame and avoids a duplicate initial
selection. Preserved evidence is in `rejected-player-initialization/`. The final
opening is stationary; its largest later joint step0.0662 occurs during the
jump, not initialization. No motion/GPU rerun was used for the player fix.

Deliverables are under `experiments/out/salvage_sam_game_suite/`: combined BLEND
and GLB, an interactive Godot project, four-action overview, actual-engine
transition video, per-action source/body/target comparisons, and hash-bound
`suite-review.json`/`workflow-review.json`. Visual review is sampled, with
explicit limitations; the user has not accepted these new outputs. The suite
completes the requested test and exposes retained contact/crossing failures.
No solver default is promoted and no follow-on parameter sweep was run.
