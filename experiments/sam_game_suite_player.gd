extends Node3D

var player: AnimationPlayer
var current := "idle"
var elapsed := 0.0
var label: Label
var console: Node3D
var script_index := 0
var capture := false
var transitions := []
var phase_zero := {}
var previous_heads := PackedVector3Array()
var skeleton: Skeleton3D
var max_joint_step := 0.0
var joint_samples := []
var program := [[0.0, "idle"], [1.0, "walk"], [4.0, "run"], [7.0, "idle"], [8.0, "jump"], [12.1, "idle"], [13.0, "use"], [17.1, "idle"]]

func _ready() -> void:
	capture = "--capture" in OS.get_cmdline_user_args()
	phase_zero = JSON.parse_string(FileAccess.get_file_as_string("res://phase.json"))
	var doc := GLTFDocument.new()
	var state := GLTFState.new()
	assert(doc.append_from_file(ProjectSettings.globalize_path("res://salvage-game-suite.glb"), state) == OK)
	var model := doc.generate_scene(state, 24)
	add_child(model)
	player = model.find_children("*", "AnimationPlayer", true, false)[0]
	skeleton = model.find_children("*", "Skeleton3D", true, false)[0]
	for name in ["idle", "walk", "run", "jump", "use"]:
		assert(player.has_animation(name), "Missing action " + name)
		player.get_animation(name).loop_mode = Animation.LOOP_LINEAR if name in ["idle", "walk", "run"] else Animation.LOOP_NONE
	var environment := WorldEnvironment.new()
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color("263343")
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color.WHITE
	env.ambient_light_energy = 0.65
	environment.environment = env
	add_child(environment)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-55, -35, 0)
	sun.light_energy = 1.5
	sun.shadow_enabled = true
	add_child(sun)
	var floor := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(12, 12)
	floor.mesh = plane
	var material := StandardMaterial3D.new()
	material.albedo_color = Color("8f969e")
	floor.material_override = material
	add_child(floor)
	var cam := Camera3D.new()
	cam.position = Vector3(1.5, 0.95, 1.8)
	add_child(cam)
	cam.look_at(Vector3(0, 0.4, 0))
	cam.current = true
	cam.fov = 36
	var props = JSON.parse_string(FileAccess.get_file_as_string("res://prop.json"))
	var b = props.button_center
	console = Node3D.new()
	add_child(console)
	var box := MeshInstance3D.new()
	var cube := BoxMesh.new()
	cube.size = Vector3(props.console_width, b[2], props.console_depth)
	box.mesh = cube
	box.position = Vector3(b[0], b[2] / 2, -b[1])
	material = StandardMaterial3D.new()
	material.albedo_color = Color("333b44")
	box.material_override = material
	console.add_child(box)
	var button := MeshInstance3D.new()
	var sphere := SphereMesh.new()
	sphere.radius = props.button_radius
	sphere.height = props.button_radius * 0.7
	button.mesh = sphere
	button.position = Vector3(b[0], b[2], -b[1])
	material = StandardMaterial3D.new()
	material.albedo_color = Color("ed3946")
	button.material_override = material
	console.add_child(button)
	var layer := CanvasLayer.new()
	add_child(layer)
	label = Label.new()
	label.position = Vector2(28, 22)
	label.add_theme_font_size_override("font_size", 26)
	layer.add_child(label)
	var bar := HBoxContainer.new()
	bar.position = Vector2(28, 70)
	layer.add_child(bar)
	for name in ["idle", "walk", "run", "jump", "use"]:
		var button_ui := Button.new()
		button_ui.text = name.capitalize()
		button_ui.pressed.connect(func(): select(name))
		bar.add_child(button_ui)
	select("idle")
	# Evaluate the initial animation before the first rendered frame or measurement.
	player.play("idle", 0.0)
	player.advance(0.0)
	if capture: script_index = 1

func select(name: String) -> void:
	var matched_phase := -1.0
	if current in ["walk", "run"] and name in ["walk", "run"] and player.is_playing():
		var previous_phase := player.current_animation_position / player.get_animation(current).length
		matched_phase = fposmod(previous_phase - phase_zero[current] + phase_zero[name], 1.0)
	current = name
	player.play(name, 0.18)
	if matched_phase >= 0:
		player.seek(matched_phase * player.get_animation(name).length, false)
	console.visible = name == "use"
	label.text = "Salvage  /  " + name.capitalize() + "  /  test preview"
	transitions.append({"time": elapsed, "action": name, "matched_cycle_phase": matched_phase})

func _process(delta: float) -> void:
	elapsed += delta
	if capture:
		if script_index < program.size() and elapsed >= program[script_index][0]:
			select(program[script_index][1])
			script_index += 1
		skeleton.force_update_all_bone_transforms()
		var heads := PackedVector3Array()
		var serialized := []
		for i in range(skeleton.get_bone_count()):
			heads.append(skeleton.get_bone_global_pose(i).origin)
			serialized.append([heads[i].x, heads[i].y, heads[i].z])
		joint_samples.append({"time": elapsed, "action": current, "joints": serialized})
		if previous_heads.size() == heads.size():
			for i in range(heads.size()): max_joint_step = max(max_joint_step, heads[i].distance_to(previous_heads[i]))
		previous_heads = heads
		if elapsed > 18.3:
			FileAccess.open("res://transition-joints.json", FileAccess.WRITE).store_string(JSON.stringify(joint_samples))
			FileAccess.open("res://transition-review.json", FileAccess.WRITE).store_string(JSON.stringify({"transitions": transitions, "max_joint_step": max_joint_step, "crossfade_seconds": 0.18, "engine": Engine.get_version_info().string, "limits": "Actual runtime playback; joint-step measurement is not contact or visual acceptance."}))
			get_tree().quit()
	elif current in ["jump", "use"] and not player.is_playing(): select("idle")

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventKey and event.pressed and not event.echo:
		var choices := {KEY_1: "idle", KEY_2: "walk", KEY_3: "run", KEY_4: "jump", KEY_5: "use"}
		if choices.has(event.keycode): select(choices[event.keycode])
