"""Package an isolated, runnable Godot review of the selected animated export."""
import argparse
import json
import shutil
from pathlib import Path

PROJECT = '''config_version=5
[application]
config/name="Salvage run review"
run/main_scene="res://main.tscn"
[display]
window/size/viewport_width=960
window/size/viewport_height=720
[rendering]
renderer/rendering_method="gl_compatibility"
environment/defaults/default_clear_color=Color(0.045, 0.065, 0.09, 1)
'''
SCENE = '''[gd_scene load_steps=2 format=3]
[ext_resource type="Script" path="res://review.gd" id="1"]
[node name="Review" type="Node3D"]
script = ExtResource("1")
'''
SCRIPT = '''extends Node3D
const Curves = preload("res://salvage_hermite_player.gd")
var actor: Node3D
var skeleton: Skeleton3D
var camera: Camera3D
var ground: Node3D
var clip: Dictionary
var seconds := 0.0
var paused := false
var view := 0
var capture := false
var label: Label

func _ready() -> void:
    clip = JSON.parse_string(FileAccess.get_file_as_string("res://run.json"))
    capture = "--capture" in OS.get_cmdline_user_args()
    var document := GLTFDocument.new()
    var state := GLTFState.new()
    if document.append_from_file("res://character.glb", state, 64) != OK:
        push_error("Character import failed")
        get_tree().quit(1)
        return
    actor = document.generate_scene(state, 72)
    add_child(actor)
    skeleton = actor.find_children("*", "Skeleton3D", true, false)[0]
    for player in actor.find_children("*", "AnimationPlayer", true, false):
        player.stop()
    var world := WorldEnvironment.new()
    world.environment = Environment.new()
    world.environment.background_mode = Environment.BG_COLOR
    world.environment.background_color = Color("101923")
    world.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
    world.environment.ambient_light_color = Color("bfd2ea")
    world.environment.ambient_light_energy = 0.65
    add_child(world)
    var sun := DirectionalLight3D.new()
    sun.rotation_degrees = Vector3(-45, -35, 0)
    sun.light_energy = 1.4
    sun.shadow_enabled = true
    add_child(sun)
    ground = Node3D.new()
    add_child(ground)
    var floor := MeshInstance3D.new()
    var plane := PlaneMesh.new()
    plane.size = Vector2(30, 30)
    floor.mesh = plane
    var material := StandardMaterial3D.new()
    material.albedo_color = Color("293843")
    material.roughness = 1.0
    floor.material_override = material
    floor.position.y = -0.001
    ground.add_child(floor)
    var grid_material := StandardMaterial3D.new()
    grid_material.albedo_color = Color("435562")
    for i in range(-20, 21):
        for cross in [false, true]:
            var line := MeshInstance3D.new()
            var box := BoxMesh.new()
            box.size = Vector3(20, 0.001, 0.004) if cross else Vector3(0.004, 0.001, 20)
            line.mesh = box
            line.material_override = grid_material
            line.position = Vector3(0, 0.001, i*0.5) if cross else Vector3(i*0.5, 0.001, 0)
            ground.add_child(line)
    camera = Camera3D.new()
    camera.fov = 30
    add_child(camera)
    var canvas := CanvasLayer.new()
    add_child(canvas)
    label = Label.new()
    label.position = Vector2(24, 20)
    label.add_theme_font_size_override("font_size", 22)
    canvas.add_child(label)
    _pose()

func _process(delta: float) -> void:
    if not paused:
        seconds += delta
    if capture:
        view = mini(2, int(seconds / (float(clip.duration)*3)))
    _pose()

func _pose() -> void:
    Curves.apply_pose(skeleton, clip, seconds)
    actor.position.z = seconds * float(clip.actor_velocity_godot[2])
    # Recycle identical floor tiles outside the view so interactive playback
    # can keep running while the visible grid remains stationary in world space.
    ground.position.z = floorf(actor.position.z / 10.0) * 10.0
    var center := actor.position + Vector3(0, 0.56, 0)
    var offsets := [Vector3(0, 0.4, 2.65), Vector3(2.6, 0.7, 0.35), Vector3(-2.6, 0.7, 0.35)]
    camera.position = center + offsets[view]
    camera.look_at(center)
    label.text = "Salvage / repaired automated run\\n%s / Godot playback\\nSpace: pause   1-3: camera" % ["Front", "Side", "Opposite side"][view]

func _unhandled_key_input(event: InputEvent) -> void:
    if event is InputEventKey and event.pressed and not event.echo:
        match event.keycode:
            KEY_SPACE: paused = not paused
            KEY_1: view = 0
            KEY_2: view = 1
            KEY_3: view = 2
'''


def package(out: Path):
    target = out/'godot_preview'; target.mkdir(exist_ok=True)
    shutil.copy2(out/'animated.glb', target/'character.glb')
    shutil.copy2(Path(__file__).with_name('salvage_hermite_player.gd'), target/'salvage_hermite_player.gd')
    clip = json.loads((out/'hermite.json').read_text())
    result = json.loads((out/'conditioning_result.json').read_text())
    clip['actor_velocity_godot'] = [0, 0, result['belt_speed']]
    (target/'run.json').write_text(json.dumps(clip, separators=(',', ':'))+'\n')
    (target/'project.godot').write_text(PROJECT)
    (target/'main.tscn').write_text(SCENE)
    (target/'review.gd').write_text(SCRIPT)
    print(target.resolve())


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path)
    package(p.parse_args().out)
