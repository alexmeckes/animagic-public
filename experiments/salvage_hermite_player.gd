extends RefCounted

# Explicit periodic component-Hermite evaluation avoids importer tangent loss.
# Inputs are Godot-native local bone poses, exported from the inspected rig.
static func apply_pose(skeleton: Skeleton3D, clip: Dictionary, seconds: float) -> void:
	var t := fposmod(seconds, float(clip.duration))
	for track in clip.tracks:
		var times: Array = track.times
		var i := 0
		while i + 2 < times.size() and t >= float(times[i + 1]):
			i += 1
		var dt := float(times[i + 1]) - float(times[i])
		var u := clampf((t - float(times[i])) / dt, 0.0, 1.0)
		var u2 := u * u
		var u3 := u2 * u
		var value := []
		for component in range(track.values[i].size()):
			value.append((2*u3-3*u2+1)*float(track.values[i][component]) + (u3-2*u2+u)*dt*float(track.slopes[i][component]) + (-2*u3+3*u2)*float(track.values[i+1][component]) + (u3-u2)*dt*float(track.slopes[i+1][component]))
		var bone := skeleton.find_bone(track.bone)
		match int(track.kind):
			Animation.TYPE_POSITION_3D:
				skeleton.set_bone_pose_position(bone, Vector3(value[0], value[1], value[2]))
			Animation.TYPE_ROTATION_3D:
				skeleton.set_bone_pose_rotation(bone, Quaternion(value[0], value[1], value[2], value[3]).normalized())
			Animation.TYPE_SCALE_3D:
				skeleton.set_bone_pose_scale(bone, Vector3(value[0], value[1], value[2]))
