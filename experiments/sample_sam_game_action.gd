extends SceneTree

# Isolated suite sampler, including actual repeated AnimationPlayer advancement.
func _initialize() -> void:
	call_deferred("_run")

func _run() -> void:
	var args := OS.get_cmdline_user_args()
	var document := GLTFDocument.new()
	var state := GLTFState.new()
	var error := document.append_from_file(args[0], state, 64)
	if error != OK:
		push_error("GLB import failed: %s" % error)
		quit(1)
		return
	var sample_fps := int(args[2])
	var bake_fps := int(args[3])
	var model := document.generate_scene(state, bake_fps)
	root.add_child(model)
	var mesh := model.find_children("*", "MeshInstance3D", true, false)[0] as MeshInstance3D
	var skeleton := mesh.get_node(mesh.skeleton) as Skeleton3D
	var player := model.find_children("*", "AnimationPlayer", true, false)[0] as AnimationPlayer
	var animation_name := player.get_animation_list()[0]
	if args.size() > 5 and args[4] in ["select_action", "select_loop"]:
		animation_name = args[5]
		assert(player.has_animation(animation_name), "Missing requested action")
	var animation := player.get_animation(animation_name)
	animation.loop_mode = Animation.LOOP_NONE
	if args.size() > 4 and args[4] == "export_tracks":
		var tracks := []
		for track in range(animation.get_track_count()):
			var kind := animation.track_get_type(track)
			if kind not in [Animation.TYPE_POSITION_3D, Animation.TYPE_ROTATION_3D, Animation.TYPE_SCALE_3D]:
				continue
			var path := animation.track_get_path(track)
			if path.get_subname_count() != 1:
				continue
			var bone_name := String(path.get_subname(0))
			if skeleton.find_bone(bone_name) < 0:
				continue
			var times := []
			var values := []
			for key in range(animation.track_get_key_count(track)):
				times.append(animation.track_get_key_time(track, key))
				var value = animation.track_get_key_value(track, key)
				values.append([value.x, value.y, value.z, value.w] if kind == Animation.TYPE_ROTATION_3D else [value.x, value.y, value.z])
			tracks.append({"bone": bone_name, "kind": kind, "times": times, "values": values})
		FileAccess.open(args[1], FileAccess.WRITE).store_string(JSON.stringify({"duration": animation.length, "tracks": tracks}))
		print("Exported native bone tracks: ", tracks.size())
		quit()
		return
	var hermite = null
	var hermite_player = null
	if args.size() > 4 and args[4] == "hermite":
		hermite = JSON.parse_string(FileAccess.get_file_as_string(args[5]))
		hermite_player = load(get_script().resource_path.get_base_dir().path_join("salvage_hermite_player.gd"))
	var native_cubic := args.size() > 4 and args[4] == "native_cubic"
	if native_cubic:
		animation.loop_mode = Animation.LOOP_LINEAR
		for track in range(animation.get_track_count()):
			if animation.track_get_type(track) in [Animation.TYPE_POSITION_3D, Animation.TYPE_ROTATION_3D, Animation.TYPE_SCALE_3D]:
				var count := animation.track_get_key_count(track)
				if count > 1 and abs(animation.track_get_key_time(track, count - 1) - animation.length) < 0.00001:
					animation.track_remove_key(track, count - 1)
				if args.size() > 5:
					var stride := int(args[5])
					for key in range(animation.track_get_key_count(track) - 1, -1, -1):
						if key % stride != 0:
							animation.track_remove_key(track, key)
				animation.track_set_interpolation_type(track, Animation.INTERPOLATION_CUBIC)
				animation.track_set_interpolation_loop_wrap(track, true)
		ResourceSaver.save(animation, args[1] + ".animation.tres")
	if hermite == null:
		player.play(animation_name)
	else:
		player.stop()
	var rest := PackedVector3Array()
	var bones := PackedInt32Array()
	var weights := PackedFloat32Array()
	var indices := PackedInt32Array()
	for surface in range(mesh.mesh.get_surface_count()):
		var arrays := mesh.mesh.surface_get_arrays(surface)
		var offset := rest.size()
		rest.append_array(arrays[Mesh.ARRAY_VERTEX])
		bones.append_array(arrays[Mesh.ARRAY_BONES])
		weights.append_array(arrays[Mesh.ARRAY_WEIGHTS])
		for index in arrays[Mesh.ARRAY_INDEX]:
			indices.append(index + offset)
	var loop_test := args.size() > 4 and args[4] in ["loop_test", "select_loop"]
	if loop_test:
		animation.loop_mode = Animation.LOOP_LINEAR
		player.play(animation_name)
		player.advance(0)
	var frames := int(round(animation.length * sample_fps * (3 if loop_test else 1))) + 1
	var file := FileAccess.open(args[1], FileAccess.WRITE)
	for frame in range(frames):
		if loop_test:
			if frame > 0:
				player.advance(1.0 / sample_fps)
		elif hermite == null:
			player.seek(float(frame) / sample_fps, true)
		else:
			hermite_player.apply_pose(skeleton, hermite, float(frame) / sample_fps)
		skeleton.force_update_all_bone_transforms()
		var palette: Array[Transform3D] = []
		for bind in range(mesh.skin.get_bind_count()):
			var bone := mesh.skin.get_bind_bone(bind)
			if bone < 0:
				bone = skeleton.find_bone(mesh.skin.get_bind_name(bind))
			palette.append(skeleton.global_transform * skeleton.get_bone_global_pose(bone) * mesh.skin.get_bind_pose(bind))
		var output := PackedFloat32Array()
		output.resize(rest.size() * 3)
		for vertex in range(rest.size()):
			var position := Vector3.ZERO
			var influences := bones.size() / rest.size()
			for slot in range(influences):
				var index := vertex * influences + slot
				position += (palette[bones[index]] * rest[vertex]) * weights[index]
			# glTF/Godot Y up -> inspected Blender world Z up.
			output[vertex * 3] = position.x
			output[vertex * 3 + 1] = -position.z
			output[vertex * 3 + 2] = position.y
		file.store_buffer(output.to_byte_array())
	file.close()
	var rest_output := PackedFloat32Array()
	for vertex in rest:
		var position := mesh.global_transform * vertex
		rest_output.append_array([position.x, -position.z, position.y])
	FileAccess.open(args[1] + ".rest.bin", FileAccess.WRITE).store_buffer(rest_output.to_byte_array())
	var meta := {"frames": frames, "vertices": rest.size(), "fps": sample_fps,
		"native_cubic": native_cubic, "loop_test": loop_test,
		"hermite": hermite != null,
		"import_bake_fps": bake_fps, "duration": animation.length, "animation": animation_name,
		"indices": Array(indices), "engine": Engine.get_version_info().string,
		"method": "Godot skeleton transforms; CPU skin evaluation using imported mesh and binds"}
	FileAccess.open(args[1] + ".json", FileAccess.WRITE).store_string(JSON.stringify(meta))
	print("Sampled ", frames, " frames, ", rest.size(), " vertices, ", animation_name)
	quit()
