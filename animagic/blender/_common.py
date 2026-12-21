"""Shared helpers for scripts executed inside Blender (``blender -b --python script.py -- args``)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


# ---------------------------------------------------------------- args / result
def script_args() -> list[str]:
    argv = sys.argv
    return argv[argv.index("--") + 1:] if "--" in argv else []


def make_parser(desc: str) -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=desc)


def emit(result: dict) -> None:
    print("ANIMAGIC_RESULT:" + json.dumps(result), flush=True)


def fail(msg: str) -> None:
    emit({"ok": False, "error": msg})
    sys.exit(1)


# ---------------------------------------------------------------- scene basics
def reset_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_glb(path: str) -> list:
    """Import a GLB and return the new objects, minus helper meshes the importer adds as bone display shapes.

    Blender >= 4.2's glTF importer (bone heuristic "BLENDER") creates a hidden mesh object (an icosphere at
    the origin) and assigns it as the custom shape of every bone. It lives in bpy.data.objects, so it would
    otherwise leak into bounding boxes, vertex bakes and exports.
    """
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    new = [o for o in bpy.data.objects if o not in before]
    shapes = set()
    for arm in (o for o in new if o.type == "ARMATURE"):
        for pb in arm.pose.bones:
            if pb.custom_shape is not None:
                shapes.add(pb.custom_shape)
                pb.custom_shape = None
    for shape in shapes:
        if shape in new:
            new.remove(shape)
        bpy.data.objects.remove(shape)
    return new


def mesh_objects(objs=None) -> list:
    pool = objs if objs is not None else bpy.data.objects
    return sorted([o for o in pool if o.type == "MESH"], key=lambda o: o.name)


def armature_objects(objs=None) -> list:
    pool = objs if objs is not None else bpy.data.objects
    return sorted([o for o in pool if o.type == "ARMATURE"], key=lambda o: o.name)


def single_armature():
    arms = armature_objects()
    if not arms:
        fail("no armature found in scene")
    return arms[0]


def world_bbox(mesh_objs) -> tuple[Vector, Vector]:
    pts = [o.matrix_world @ Vector(c) for o in mesh_objs for c in o.bound_box]
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return mn, mx


def ensure_materials(mesh_objs, rgb=(0.6, 0.6, 0.62)) -> None:
    for o in mesh_objs:
        if o.data.materials and any(m is not None for m in o.data.materials):
            continue
        mat = bpy.data.materials.new("AnimagicDefault")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf:
            bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.6
        if o.data.materials:
            o.data.materials[0] = mat
        else:
            o.data.materials.append(mat)


def apply_tracking_material(mesh_objs, arm_obj=None, noise_scale: float = 16.0, style: str = "noise") -> dict:
    """Replace materials with a tracking-friendly look: every vertex takes a flat colour for its dominant vertex
    group (= bone), multiplied by high-frequency noise in *undeformed* (Generated) coordinates so the pattern sticks
    to the surface while the character moves. Mirror-image bones (left/right legs) get complementary hues, so a
    tracker patch that drifts onto the other leg can be caught by colour. Appearance is irrelevant for motion
    extraction: this makes the video easier to track, not nicer to look at. Returns the palette per bone name."""
    import colorsys
    from animagic.rig import mirror_pairs

    names = []
    for o in mesh_objs:
        for vg in o.vertex_groups:
            if vg.name not in names:
                names.append(vg.name)
    heads = None
    if arm_obj is not None:
        bl = {b.name: b for b in arm_obj.data.bones}
        if all(n in bl for n in names):
            heads = np.array([list(bl[n].head_local) for n in names], dtype=np.float64)
    pairs = mirror_pairs(names, heads) if names else {}
    hue_of: dict[str, float] = {}
    k = 0
    for i, n in enumerate(names):
        if n in hue_of:
            continue
        h = (k * 0.61803398875) % 1.0
        k += 1
        j = pairs.get(i)
        if j is not None and j != i:
            h = h * 0.5                       # the pair spans [h, h + 0.5]: complementary
            hue_of[names[j]] = (h + 0.5) % 1.0
        hue_of[n] = h
    palette = {n: (*colorsys.hsv_to_rgb(h, 0.9, 1.0), 1.0) for n, h in hue_of.items()}
    palette["__none__"] = (0.5, 0.5, 0.5, 1.0)

    mat = bpy.data.materials.new("AnimagicTracking")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "TrackColor"
    tc = nt.nodes.new("ShaderNodeTexCoord")
    if style == "cells":  # sharp-edged random cells with dark seams: corners for a point tracker to lock onto
        vor = nt.nodes.new("ShaderNodeTexVoronoi")
        vor.feature = "F1"
        vor.inputs["Scale"].default_value = noise_scale * 1.5
        vor.inputs["Randomness"].default_value = 1.0
        nt.links.new(tc.outputs["Generated"], vor.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange")            # per-cell random brightness
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = 1.0
        mr.inputs["To Min"].default_value = 0.3
        mr.inputs["To Max"].default_value = 1.0
        nt.links.new(vor.outputs["Color"], mr.inputs["Value"])
        edge = nt.nodes.new("ShaderNodeTexVoronoi")        # distance to the cell edge -> dark seams
        edge.feature = "DISTANCE_TO_EDGE"
        edge.inputs["Scale"].default_value = noise_scale * 1.5
        nt.links.new(tc.outputs["Generated"], edge.inputs["Vector"])
        seam = nt.nodes.new("ShaderNodeMapRange")
        seam.inputs["From Min"].default_value = 0.0
        seam.inputs["From Max"].default_value = 0.06
        seam.inputs["To Min"].default_value = 0.15
        seam.inputs["To Max"].default_value = 1.0
        nt.links.new(edge.outputs["Distance"], seam.inputs["Value"])
        fac = nt.nodes.new("ShaderNodeMath")
        fac.operation = "MULTIPLY"
        nt.links.new(mr.outputs["Result"], fac.inputs[0])
        nt.links.new(seam.outputs["Result"], fac.inputs[1])
        fac_out = fac.outputs["Value"]
    else:
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = noise_scale
        noise.inputs["Detail"].default_value = 5.0
        noise.inputs["Roughness"].default_value = 0.7
        nt.links.new(tc.outputs["Generated"], noise.inputs["Vector"])
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.inputs["From Min"].default_value = 0.4
        mr.inputs["From Max"].default_value = 0.6
        mr.inputs["To Min"].default_value = 0.35
        mr.inputs["To Max"].default_value = 1.0
        nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])
        fac_out = mr.outputs["Result"]
    mul = nt.nodes.new("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    nt.links.new(attr.outputs["Color"], mul.inputs[0])
    nt.links.new(fac_out, mul.inputs[1])
    if style == "unlit":  # emission only: the colours do not change with lighting or viewing angle
        out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        emis = nt.nodes.new("ShaderNodeEmission")
        emis.inputs["Strength"].default_value = 1.0
        nt.links.new(mul.outputs["Vector"], emis.inputs["Color"])
        if out_node:
            nt.links.new(emis.outputs["Emission"], out_node.inputs["Surface"])
    elif bsdf:
        nt.links.new(mul.outputs["Vector"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.9
        for key in ("Specular IOR Level", "Specular"):
            if key in bsdf.inputs:
                bsdf.inputs[key].default_value = 0.1
                break
    for o in mesh_objs:
        me = o.data
        ca = me.color_attributes.get("TrackColor") or me.color_attributes.new("TrackColor", "FLOAT_COLOR", "POINT")
        gname = [vg.name for vg in o.vertex_groups]
        for v in me.vertices:
            best = max(v.groups, key=lambda g: g.weight, default=None)
            ca.data[v.index].color = palette[gname[best.group]] if best is not None and best.group < len(gname) else palette["__none__"]
        for poly in me.polygons:
            poly.material_index = 0
        me.materials.clear()
        me.materials.append(mat)
    colours = {n: [float(c) for c in rgba[:3]] for n, rgba in palette.items() if n != "__none__"}
    return {"parts_coloured": len(colours), "mirrored_pairs": len(pairs) // 2, "noise_scale": noise_scale, "style": style, "colours": colours}


def setup_world(rgb=(0.80, 0.80, 0.83)) -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("AnimagicWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (*rgb, 1.0)
        bg.inputs[1].default_value = 1.0


def pick_engine() -> str:
    keys = [i.identifier for i in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    for cand in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        if cand in keys:
            return cand
    return "CYCLES"


def setup_render(size: int = 1024, samples: int = 16) -> None:
    scene = bpy.context.scene
    r = scene.render
    r.engine = pick_engine()
    r.resolution_x = size
    r.resolution_y = size
    r.resolution_percentage = 100
    r.film_transparent = False
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    try:
        scene.eevee.taa_render_samples = samples
    except Exception:
        pass
    try:
        scene.view_settings.view_transform = "Standard"
    except Exception:
        pass


def add_lights() -> None:
    def sun(name, rot, energy):
        light = bpy.data.lights.new(name, "SUN")
        light.energy = energy
        o = bpy.data.objects.new(name, light)
        bpy.context.scene.collection.objects.link(o)
        o.rotation_euler = rot
        return o

    sun("Key", (math.radians(50), math.radians(-15), math.radians(-35)), 3.0)
    sun("Fill", (math.radians(60), math.radians(20), math.radians(120)), 1.2)
    sun("Rim", (math.radians(-40), 0.0, math.radians(180)), 1.5)


# view directions expressed as (forward, left) coefficients relative to the subject's facing direction
VIEW_COEFS = {
    "front": (1, 0),
    "three_quarter": (1, 1),
    "side": (0, 1),
    "side_high": (0, 1),       # side view from ~30 deg above: the far legs show above the near ones
    "back": (-1, 0),
    "three_quarter_back": (-1, 1),
    "three_quarter_right": (1, -1),   # front three-quarter from the other side: sees the legs the side view hides
}
VIEW_ELEV = {"side_high": 30.0}
DEFAULT_FRONT = Vector((0, -1, 0))  # glTF +Z forward == Blender -Y


def detect_front(points: np.ndarray, fallback: Vector = DEFAULT_FRONT, min_confidence: float = 0.08) -> tuple[Vector, float]:
    """Guess which horizontal direction a character faces: the head end is the taller end.

    Takes the horizontal principal axis of the mesh, then looks at which end the highest vertices sit.
    Returns (unit vector, confidence in [0,1]); falls back to the glTF convention when unsure (humanoids).
    """
    pts = np.asarray(points, dtype=np.float64)
    xy = pts[:, :2] - pts[:, :2].mean(0)
    cov = xy.T @ xy / max(len(xy), 1)
    w, v = np.linalg.eigh(cov)
    axis = v[:, np.argmax(w)]
    proj = xy @ axis
    extent = float(proj.max() - proj.min()) or 1.0
    z = pts[:, 2]
    top = z >= z.min() + 0.75 * (z.max() - z.min())
    if top.sum() < 10:
        return fallback, 0.0
    score = float(proj[top].mean() - proj.mean()) / extent
    if abs(score) < min_confidence:
        return fallback, abs(score)
    d = axis * (1.0 if score > 0 else -1.0)
    return Vector((float(d[0]), float(d[1]), 0.0)).normalized(), min(1.0, abs(score) / 0.3)


def view_direction(name: str, elev_deg: float = 10.0, front: Vector | None = None) -> Vector:
    """Unit vector from subject center toward the camera, relative to the subject's facing direction."""
    if name == "top":
        return Vector((0, -0.001, 1)).normalized()
    f = (front or DEFAULT_FRONT).normalized()
    left = Vector((-f.y, f.x, 0.0))  # 90 degrees counter-clockwise from the front
    a, b = VIEW_COEFS[name]
    d = (f * a + left * b).normalized()
    e = math.radians(VIEW_ELEV.get(name, elev_deg))
    return Vector((d.x * math.cos(e), d.y * math.cos(e), math.sin(e))).normalized()


def camera_params(cam_obj) -> dict:
    """Everything needed to reproduce this camera's projection outside Blender."""
    scene = bpy.context.scene
    r = scene.render
    cam = cam_obj.data
    return {"location": list(cam_obj.location), "rotation_quaternion": list(cam_obj.matrix_world.to_quaternion()),
            "matrix_world": [list(row) for row in cam_obj.matrix_world], "lens_mm": cam.lens,
            "sensor_width_mm": cam.sensor_width, "sensor_height_mm": cam.sensor_height, "sensor_fit": cam.sensor_fit,
            "shift_x": cam.shift_x, "shift_y": cam.shift_y, "clip_start": cam.clip_start, "clip_end": cam.clip_end,
            "resolution": [r.resolution_x, r.resolution_y], "pixel_aspect": [r.pixel_aspect_x, r.pixel_aspect_y]}


def add_camera(center: Vector, direction: Vector, size: float, lens: float = 50.0, margin: float = 1.15,
               corners=None, points=None, square_safe: bool = False):
    """Place a camera looking at ``center`` from ``direction``.

    With ``points`` (world-space (N,3) array) or ``corners`` the distance is solved by bisection so the
    projected silhouette fits the field of view with ``margin``, and the lens shift centres it.
    Otherwise a sphere of diameter ``size`` is fitted. ``square_safe`` fits both axes to the smaller FOV
    so the subject also survives a centre square crop (video models / R-DMesh).
    """
    scene = bpy.context.scene
    r = scene.render
    aspect = (r.resolution_x * r.pixel_aspect_x) / max(1e-6, r.resolution_y * r.pixel_aspect_y)
    tan_long = 18.0 / lens  # 36mm sensor along the longer image side (sensor_fit AUTO)
    tan_x = tan_long if aspect >= 1.0 else tan_long * aspect
    tan_y = tan_long / aspect if aspect >= 1.0 else tan_long
    if square_safe:
        tan_x = tan_y = min(tan_x, tan_y)
    direction = direction.normalized()
    rot = (-direction).to_track_quat("-Z", "Y")
    shift_x = shift_y = 0.0
    pts = None
    if points is not None and len(points):
        pts = np.asarray(points, dtype=np.float64)
    elif corners:
        pts = np.array([[c.x, c.y, c.z] for c in corners], dtype=np.float64)
    if pts is not None:
        R = np.array(rot.to_matrix(), dtype=np.float64)  # world <- camera
        local = (pts - np.array(center)) @ R  # camera-space coordinates (camera +Z points at the camera)
        zmax = float(local[:, 2].max())

        def ranges(d):
            depth = d - local[:, 2]
            u = local[:, 0] / depth
            v = local[:, 1] / depth
            return u.min(), u.max(), v.min(), v.max()

        def fits(d):
            u0, u1, v0, v1 = ranges(d)
            return (u1 - u0) / 2 * margin <= tan_x and (v1 - v0) / 2 * margin <= tan_y

        lo, hi = zmax + 1e-3, zmax + 1e-3 + 10.0 * max(size, 1e-3)
        while not fits(hi):
            hi *= 2.0
        for _ in range(40):
            mid = (lo + hi) / 2.0
            if fits(mid):
                hi = mid
            else:
                lo = mid
        dist = hi
        u0, u1, v0, v1 = ranges(dist)
        shift_x = ((u0 + u1) / 2.0) / (2.0 * tan_long)
        shift_y = ((v0 + v1) / 2.0) / (2.0 * tan_long)
    else:
        dist = (size * margin / 2.0) / min(tan_x, tan_y)
    cam = bpy.data.cameras.new("AnimagicCam")
    cam.lens = lens
    cam.sensor_fit = "AUTO"
    cam.shift_x = shift_x
    cam.shift_y = shift_y
    cam.clip_end = max(1000.0, dist * 10.0)
    o = bpy.data.objects.new("AnimagicCam", cam)
    scene.collection.objects.link(o)
    o.location = center + direction * dist
    o.rotation_euler = rot.to_euler()
    scene.camera = o
    return o


def bbox_corners(mn: Vector, mx: Vector) -> list:
    return [Vector((x, y, z)) for x in (mn.x, mx.x) for y in (mn.y, mx.y) for z in (mn.z, mx.z)]


def sample_points(mesh_objs, frames, max_points: int = 20000) -> np.ndarray:
    """World-space vertex positions of the evaluated meshes at the given frames, subsampled."""
    chunks = []
    for f in frames:
        verts, _, _ = bake_vertices(mesh_objs, f, f)
        chunks.append(verts[0])
    pts = np.concatenate(chunks, axis=0)
    if pts.shape[0] > max_points:
        idx = np.random.default_rng(0).choice(pts.shape[0], max_points, replace=False)
        pts = pts[idx]
    return pts


def render_still(path: str) -> None:
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def render_animation_mp4(path: str, start: int, end: int, fps: float, size: int | None = 512) -> str:
    """Render the scene's animation as a PNG sequence and encode it to H.264 with ffmpeg.

    Avoids Blender's movie-output API, which changed between 4.x and 5.x.
    """
    import shutil
    import subprocess
    import tempfile

    scene = bpy.context.scene
    r = scene.render
    if size:
        setup_render(size=size, samples=8)
    scene.frame_start = start
    scene.frame_end = end
    r.fps = max(1, round(fps))
    r.fps_base = r.fps / fps
    tmp = tempfile.mkdtemp(prefix="animagic_preview_")
    r.filepath = os.path.join(tmp, "frame_")
    bpy.ops.render.render(animation=True)
    ffmpeg = os.environ.get("ANIMAGIC_FFMPEG") or shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    subprocess.run([ffmpeg, "-y", "-v", "error", "-framerate", str(float(fps)), "-start_number", str(start),
                    "-i", os.path.join(tmp, "frame_%04d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",  # H.264 needs even sizes
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(path)], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return str(path)


def build_camera(params: dict):
    scene = bpy.context.scene
    r = scene.render
    r.resolution_x, r.resolution_y = params["resolution"]
    r.resolution_percentage = 100
    cam = bpy.data.cameras.new("ProjCam")
    cam.lens = params["lens_mm"]
    cam.sensor_width = params["sensor_width_mm"]
    cam.sensor_height = params["sensor_height_mm"]
    cam.sensor_fit = params["sensor_fit"]
    cam.shift_x = params["shift_x"]
    cam.shift_y = params["shift_y"]
    cam.clip_start, cam.clip_end = params["clip_start"], params["clip_end"]
    o = bpy.data.objects.new("ProjCam", cam)
    scene.collection.objects.link(o)
    o.matrix_world = Matrix(params["matrix_world"])
    scene.camera = o
    bpy.context.view_layer.update()
    return o




# ---------------------------------------------------------------- baking
def bake_vertices(mesh_objs, frame_start: int, frame_end: int, substeps: int = 1):
    """Evaluate the depsgraph per frame and return (verts (T,V,3), faces (F,3), objects)."""
    scene = bpy.context.scene
    counts: list[dict] = []
    faces_all: list[np.ndarray] = []
    frames: list[np.ndarray] = []
    v_total = 0
    if not isinstance(substeps, int) or not 1 <= substeps <= 16:
        raise ValueError('substeps must be an integer from 1 to 16')
    times = frame_start + np.arange((frame_end-frame_start)*substeps+1)/substeps
    for fi, f in enumerate(times):
        scene.frame_set(int(np.floor(f)), subframe=float(f % 1))
        dg = bpy.context.evaluated_depsgraph_get()
        chunks = []
        for o in mesh_objs:
            ev = o.evaluated_get(dg)
            me = ev.to_mesh()
            n = len(me.vertices)
            buf = np.empty(n * 3, dtype=np.float32)
            me.vertices.foreach_get("co", buf)
            v = buf.reshape(n, 3).astype(np.float64)
            mw = np.array(ev.matrix_world, dtype=np.float64)
            v = v @ mw[:3, :3].T + mw[:3, 3]
            if fi == 0:
                me.calc_loop_triangles()
                tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int32)
                me.loop_triangles.foreach_get("vertices", tris)
                faces_all.append(tris.reshape(-1, 3) + v_total)
                counts.append({"name": o.name, "v_offset": v_total, "v_count": n})
                v_total += n
            chunks.append(v.astype(np.float32))
            ev.to_mesh_clear()
        frames.append(np.concatenate(chunks, axis=0))
    verts = np.stack(frames, axis=0)
    faces = np.concatenate(faces_all, axis=0) if faces_all else np.zeros((0, 3), np.int32)
    return verts, faces, counts


# ---------------------------------------------------------------- skinning helpers
def _segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(ab @ ab) or 1e-12
    t = np.clip(((p - a) @ ab) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab
    return np.linalg.norm(p - proj, axis=1)


def skin_by_nearest_bones(mesh_obj, arm_obj, k: int = 2, sigma: float | None = None) -> None:
    """Deterministic fallback skinning: soft weights from distance to the k nearest bone segments."""
    bones = list(arm_obj.data.bones)
    me = mesh_obj.data
    n = len(me.vertices)
    buf = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", buf)
    mw = np.array(mesh_obj.matrix_world, dtype=np.float64)
    vw = buf.reshape(n, 3).astype(np.float64) @ mw[:3, :3].T + mw[:3, 3]
    aw = arm_obj.matrix_world
    segs = [(np.array(aw @ b.head_local), np.array(aw @ b.tail_local)) for b in bones]
    D = np.stack([_segment_distance(vw, a, b) for a, b in segs], axis=1)
    if sigma is None:
        mn, mx = world_bbox([mesh_obj])
        sigma = 0.12 * max(mx - mn)
    W = np.exp(-((D / sigma) ** 2)) + 1e-9
    k = min(k, len(bones))
    idx = np.argsort(-W, axis=1)[:, :k]
    for g in list(mesh_obj.vertex_groups):
        mesh_obj.vertex_groups.remove(g)
    groups = [mesh_obj.vertex_groups.new(name=b.name) for b in bones]
    for vi in range(n):
        ws = W[vi, idx[vi]]
        s = float(ws.sum())
        for bi, w in zip(idx[vi], ws):
            if w / s > 1e-3:
                groups[int(bi)].add([vi], float(w / s), "REPLACE")
    if not any(m.type == "ARMATURE" for m in mesh_obj.modifiers):
        mod = mesh_obj.modifiers.new("Armature", "ARMATURE")
        mod.object = arm_obj
    mesh_obj.parent = arm_obj
    mesh_obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()


def weight_coverage(mesh_obj, arm_obj) -> float:
    """Fraction of vertices with non-trivial total weight in groups named after bones."""
    names = {b.name for b in arm_obj.data.bones}
    gidx = {g.index for g in mesh_obj.vertex_groups if g.name in names}
    if not gidx:
        return 0.0
    ok = 0
    for v in mesh_obj.data.vertices:
        if sum(ge.weight for ge in v.groups if ge.group in gidx) > 0.01:
            ok += 1
    return ok / max(1, len(mesh_obj.data.vertices))


def parent_with_weights(mesh_objs, arm_obj, min_coverage: float = 0.98) -> str:
    """Try Blender's automatic (heat) weights; fall back to nearest-bone skinning."""
    method = "auto"
    try:
        for o in mesh_objs:
            o.select_set(True)
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        with bpy.context.temp_override(active_object=arm_obj, object=arm_obj,
                                       selected_objects=list(mesh_objs) + [arm_obj],
                                       selected_editable_objects=list(mesh_objs) + [arm_obj]):
            bpy.ops.object.parent_set(type="ARMATURE_AUTO")
    except Exception as exc:  # noqa: BLE001
        print(f"[animagic] ARMATURE_AUTO failed: {exc}")
        method = "nearest"
    if method == "auto":
        for o in mesh_objs:
            if weight_coverage(o, arm_obj) < min_coverage:
                method = "nearest"
                break
    if method == "nearest":
        for o in mesh_objs:
            skin_by_nearest_bones(o, arm_obj)
    return method


def bones_dfs(arm_obj) -> list:
    """Bones in parent-first depth-first order."""
    out = []

    def rec(b):
        out.append(b)
        for c in sorted(b.children, key=lambda x: x.name):
            rec(c)

    for r in sorted((b for b in arm_obj.data.bones if b.parent is None), key=lambda x: x.name):
        rec(r)
    return out


def iter_fcurves(action):
    """Yield every F-curve of an action across the legacy (<4.4) and layered/slotted (>=4.4) APIs."""
    if hasattr(action, "fcurves"):
        yield from action.fcurves
        return
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for cb in strip.channelbags:
                yield from cb.fcurves


def export_glb(path: str, animations: bool) -> None:
    kwargs = dict(filepath=str(path), export_format="GLB", export_yup=True, export_skins=True,
                  export_animations=animations, export_apply=False, export_morph=True)
    bpy.ops.export_scene.gltf(**kwargs)
