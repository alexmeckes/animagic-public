extends Node3D

# Copy into the boar game preview project beside the two exported skeletal GLBs.
var model: Node3D
var player: AnimationPlayer
var camera: Camera3D
var status_label: Label
var playing_loop := true
var paused := false

func _ready() -> void:
	var environment := WorldEnvironment.new()
	environment.environment = Environment.new()
	environment.environment.background_mode = Environment.BG_COLOR
	environment.environment.background_color = Color("e6edf4")
	environment.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.environment.ambient_light_color = Color.WHITE
	environment.environment.ambient_light_energy = 1.1
	add_child(environment)
	var light := DirectionalLight3D.new()
	light.rotation_degrees = Vector3(-50, -25, 0)
	light.light_energy = 2.0
	light.shadow_enabled = true
	add_child(light)
	var ground := MeshInstance3D.new()
	ground.mesh = PlaneMesh.new()
	ground.mesh.size = Vector2(8, 8)
	var material := StandardMaterial3D.new()
	material.albedo_color = Color("e2e6e9")
	material.roughness = 1.0
	ground.material_override = material
	add_child(ground)
	camera = Camera3D.new()
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = 1.6
	var center := Vector3(0, .30, 0)
	camera.position = center + Vector3(1, .48, .45).normalized() * 3.0
	add_child(camera)
	camera.look_at(center)
	camera.current = true
	var ui := CanvasLayer.new()
	add_child(ui)
	status_label = Label.new()
	status_label.position = Vector2(18, 16)
	status_label.add_theme_font_size_override("font_size", 22)
	status_label.add_theme_color_override("font_color", Color("1b2532"))
	ui.add_child(status_label)
	load_clip(true)

func load_clip(looped: bool) -> void:
	if model != null:
		model.queue_free()
		model = null
	var document := GLTFDocument.new()
	var state := GLTFState.new()
	var path := "res://boar-walk-loop.glb" if looped else "res://boar-walk-rigged.glb"
	assert(document.append_from_file(path, state, 64) == OK)
	model = document.generate_scene(state, 60)
	add_child(model)
	player = model.find_children("*", "AnimationPlayer", true, false)[0] as AnimationPlayer
	var skeleton := model.find_children("*", "Skeleton3D", true, false)[0] as Skeleton3D
	assert(skeleton.get_bone_count() == 28)
	var clip := player.get_animation_list()[0]
	player.get_animation(clip).loop_mode = Animation.LOOP_LINEAR if looped else Animation.LOOP_NONE
	player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	player.play(clip)
	player.advance(0)
	playing_loop = looped
	paused = false
	status_label.text = ("BOAR WALK LOOP · 1.67 s" if looped else "AI-RECOVERED WALK · 5 s one-shot") + "\n1: one-shot   2: loop   Space: pause   R: restart\nOriginal textured mesh · 28 SkinTokens bones"

func _process(delta: float) -> void:
	if not paused and player != null:
		player.advance(delta)

func _unhandled_key_input(event: InputEvent) -> void:
	if not event.is_pressed():
		return
	if event.keycode == KEY_1:
		load_clip(false)
	elif event.keycode == KEY_2:
		load_clip(true)
	elif event.keycode == KEY_SPACE:
		paused = not paused
	elif event.keycode == KEY_R:
		load_clip(playing_loop)
