extends SceneTree

# Render the imported skeletal GLB itself for a small Godot playback receipt.
func _initialize() -> void:
	call_deferred("_run")

func _run() -> void:
	var args := OS.get_cmdline_user_args()
	var document := GLTFDocument.new()
	var state := GLTFState.new()
	assert(document.append_from_file(args[0], state, 64) == OK)
	var stage := Node3D.new()
	root.add_child(stage)
	var model := document.generate_scene(state, 60)
	stage.add_child(model)
	var player := model.find_children("*", "AnimationPlayer", true, false)[0] as AnimationPlayer
	var clip := player.get_animation_list()[0]
	var loop_clip := args[0].get_file() == "boar-walk-loop.glb"
	if loop_clip:
		player.get_animation(clip).loop_mode = Animation.LOOP_LINEAR
	player.play(clip)
	player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	var environment := WorldEnvironment.new()
	environment.environment = Environment.new()
	environment.environment.background_mode = Environment.BG_COLOR
	environment.environment.background_color = Color("dae4ee")
	environment.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	environment.environment.ambient_light_color = Color.WHITE
	environment.environment.ambient_light_energy = 1.1
	stage.add_child(environment)
	var light := DirectionalLight3D.new()
	light.rotation_degrees = Vector3(-50, -25, 0)
	light.light_energy = 2.0
	light.shadow_enabled = true
	stage.add_child(light)
	var ground := MeshInstance3D.new()
	ground.mesh = PlaneMesh.new()
	ground.mesh.size = Vector2(8, 8)
	var ground_material := StandardMaterial3D.new()
	ground_material.albedo_color = Color("e2e6e9")
	ground_material.roughness = 1.0
	ground.material_override = ground_material
	stage.add_child(ground)
	var camera := Camera3D.new()
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = 1.6
	var center := Vector3(0, .30, 0)
	camera.position = center + Vector3(1, .48, .45).normalized() * 3.0
	stage.add_child(camera)
	camera.look_at(center)
	camera.current = true
	root.size = Vector2i(900, 720)
	DirAccess.make_dir_recursive_absolute(args[1])
	for index in range(121):
		var seconds := index / 24.0
		player.seek(fposmod(seconds, player.get_animation(clip).length) if loop_clip else seconds, true)
		await process_frame
		RenderingServer.force_draw(false)
		var image := root.get_texture().get_image()
		image.save_png(args[1].path_join("%04d.png" % index))
	print("Godot rendered imported bone animation: 121 frames at 24 fps")
	quit()
