extends Node3D
# Play the actual skeletal GLB; movement and playback scale together.
var model
var player
var skeleton
var camera
var label
var duration = 1.833333333333
var speed = 0.234417036856
var elapsed = 0.0
var multiplier = 1.0
var paused = false
var capturing = false
var clip
func _ready():
	var settings = JSON.parse_string(FileAccess.get_file_as_string("res://cycle.json"))
	duration = settings["duration"]
	speed = settings["speed"]
	var doc = GLTFDocument.new()
	var state = GLTFState.new()
	assert(doc.append_from_file("res://spider-walk.glb", state, 64) == OK)
	model = doc.generate_scene(state,60)
	add_child(model)
	player = model.find_children("*","AnimationPlayer",true,false)[0]
	skeleton = model.find_children("*","Skeleton3D",true,false)[0]
	clip = player.get_animation_list()[0]
	player.get_animation(clip).loop_mode = Animation.LOOP_LINEAR
	player.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	player.play(clip)
	var env = WorldEnvironment.new()
	env.environment = Environment.new()
	env.environment.background_mode = Environment.BG_COLOR
	env.environment.background_color = Color("202c3b")
	env.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.environment.ambient_light_color = Color("b4c5e1")
	env.environment.ambient_light_energy = 0.7
	add_child(env)
	var light = DirectionalLight3D.new()
	light.rotation_degrees = Vector3(-55,-30,0)
	light.light_energy = 1.5
	light.shadow_enabled = true
	add_child(light)
	var ground = MeshInstance3D.new()
	ground.mesh = PlaneMesh.new()
	ground.mesh.size = Vector2(12,24)
	var mat = StandardMaterial3D.new()
	mat.albedo_color = Color("465769")
	mat.roughness = 0.9
	ground.material_override = mat
	add_child(ground)
	var grid_material = StandardMaterial3D.new()
	grid_material.albedo_color = Color("61758b")
	for i in range(-30,31):
		for direction in range(2):
			var line = MeshInstance3D.new()
			line.mesh = BoxMesh.new()
			line.mesh.size = Vector3(12,0.001,0.002) if direction == 0 else Vector3(0.002,0.001,12)
			line.position = Vector3(0,-0.0005,i*0.2) if direction == 0 else Vector3(i*0.2,-0.0005,0)
			line.material_override = grid_material
			add_child(line)
	camera = Camera3D.new()
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = 1.75
	camera.current = true
	add_child(camera)
	var ui = CanvasLayer.new()
	add_child(ui)
	var bg = ColorRect.new()
	bg.color = Color(0.06,0.09,0.13,0.95)
	bg.size = Vector2(1100,90)
	ui.add_child(bg)
	label = Label.new()
	label.position = Vector2(22,12)
	label.add_theme_font_size_override("font_size",24)
	ui.add_child(label)
	var footer = Label.new()
	footer.position = Vector2(22,596)
	footer.add_theme_font_size_override("font_size",17)
	footer.text = "ACTUAL GODOT PLAYBACK  |  Original mesh + 43 SkinTokens bones  |  Agent-authored contacts\nSpace: pause   R: restart   Up/Down: matched animation + travel speed"
	ui.add_child(footer)
	var args = OS.get_cmdline_user_args()
	if args.size()>1 and args[0]=="--capture":
		capturing = true
		capture(args[1])
func _apply(t):
	var phase = fposmod(t,duration)
	player.seek(phase,true)
	skeleton.force_update_all_bone_transforms()
	# Blender forward -Y becomes Godot +Z.
	model.position = Vector3(0,0,speed*t)
	var center = model.position+Vector3(0,0.28,0)
	camera.position = center+Vector3(1.05,1.15,1.6)
	camera.look_at(center)
	label.text = "SPIDER / planted walk loop\n%.2f s cycle   |   %.3f units/s at 1x   |   lap %d   |   %.2fx" % [duration,speed,int(t/duration)+1,multiplier]
func _process(delta):
	if capturing:return
	if not paused:elapsed+=delta*multiplier
	if elapsed>duration*12:elapsed=0
	_apply(elapsed)
func _unhandled_key_input(event):
	if not event.is_pressed():return
	if event.keycode==KEY_SPACE:paused=not paused
	if event.keycode==KEY_R:elapsed=0
	if event.keycode==KEY_UP:multiplier=min(2.0,multiplier+0.25)
	if event.keycode==KEY_DOWN:multiplier=max(0.25,multiplier-0.25)
func capture(folder):
	DirAccess.make_dir_recursive_absolute(folder)
	var count = int(round(duration*3*30))
	for i in range(count):
		_apply(i/30.0)
		await get_tree().process_frame
		await RenderingServer.frame_post_draw
		get_viewport().get_texture().get_image().save_png(folder.path_join("%04d.png" % i))
	print("Rendered three actual loop repetitions: ",count," frames.")
	get_tree().quit()
