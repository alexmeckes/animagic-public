"""Split-screen two-view experiment: one generated clip, two known cameras, joint solve."""
import json, sys, time, subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.config import Settings
from animagic.backends import get_backend
from animagic.camera import PinholeCamera
from animagic.rig import load_rig
from animagic.stages.video import FalProvider, VideoRequest
from animagic.stages.track import track_clip
from animagic.stages.ik import select_queries, solve_ik_views, pass2_inputs, hinge_axes_from_motion
from animagic.stages.cleanup import cleanup_motion, gait_phase, motion_vertices
from animagic.stages.fit import build_bvh
from animagic.stages.export import export_skeletal
from animagic import bvh as bvhlib

def log(m): print(f"[split] {m}", flush=True)
s = Settings()
R = Path("runs/fox/split"); R.mkdir(parents=True, exist_ok=True)
TA = Path("runs/fox/rig/turnaround_split")
cams_json = TA / "cameras.json"; cams = json.load(open(cams_json)); front = np.asarray(cams["front"], float)
rig = load_rig("runs/fox/rig/rig_data.npz")
views = ["side_high", "three_quarter_right"]
# 1. generate
video = R / "clip.mp4"
if not video.exists():
    concept = ("Split screen with a thin dark vertical divider: two locked cameras film the same 3D fox character at the same "
               "time. Left panel: side view from slightly above. Right panel: front three-quarter view from the fox's other side. "
               "Both panels show exactly the same motion, frame-synchronized, like a multi-camera recording. "
               "The fox trots forward, then stops and looks around")
    prov = FalProvider(s, sys.argv[1] if len(sys.argv) > 1 else "omni")
    res = prov.generate(VideoRequest(concept=concept, first_frame=TA / "split_seed_div.png", duration_s=8, aspect="16:9",
                                     view="two-camera split-screen"), video)
    log(f"generated with {res.provider} in {res.elapsed_s:.0f}s"); json.dump(res.request, open(R / "request.json", "w"), indent=1, default=str)
info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height,nb_frames", "-of", "json", str(video)], capture_output=True, text=True).stdout)["streams"][0]
W, H = int(info["width"]), int(info["height"]); log(f"clip {W}x{H} {info['nb_frames']} frames")
halves = {}
for k, v in enumerate(views):
    out = R / f"{v}.mp4"
    if not out.exists():
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(video), "-vf", f"crop={W//2}:{H}:{k*(W//2)}:0", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(out)], check=True)
    halves[v] = out
# 2. track each half with its own camera
backend = get_backend(s)
part, parents = rig.weights.argmax(1), rig.parents
tracks = {}
for v in views:
    cam = PinholeCamera.from_blender(cams["cameras"][v])
    proj = np.load(TA / f"projection_{v}.npz")
    char_h = float(np.ptp(cam.project(rig.verts_world)[:, 1]))
    idx, pix = select_queries(proj, max_points=s.track_max_points, part_of_vertex=part, parents=parents, margin_px=s.seed_margin * char_h)
    d = R / "track" / v
    if not (d / "tracks.npz").exists():
        log(f"tracking {v} ({len(idx)} seeds)")
        track_clip(s, backend, video=halves[v], queries0={"pixels": pix, "vert_idx": idx}, out_dir=d, rig=rig, rigged_glb=Path("runs/fox/rig/rigged.glb"),
                   cameras_json=cams_json, view=v, context=dict(rig_data="runs/fox/rig/rig_data.npz", mesh="runs/fox/rig/rigged.glb", cameras_json=str(cams_json), view=v, concept="fox", seed=0),
                   log=log, colours_json=TA / "tracking_colours.json")
    z = np.load(d / "tracks.npz")
    tracks[v] = dict(cams=cam, vert_idx=z["vert_idx"], tracks=z["tracks"].astype(np.float64), visibility=z["visibility"].astype(np.float64),
                     frame_map=np.arange(z["tracks"].shape[0]), learn_camera=False)
    log(f"{v}: {z['tracks'].shape[1]} tracks, visible {float((z['visibility'] >= 0.5).mean()):.2f}")
T = min(v["tracks"].shape[0] for v in tracks.values()); fps = float(np.load(R / "track" / views[0] / "tracks.npz")["fps"])
for v in tracks.values():
    v["tracks"], v["visibility"], v["frame_map"] = v["tracks"][:T], v["visibility"][:T], np.arange(T)
def far_vis(v):
    d = part[tracks[v]["vert_idx"]]; vis = tracks[v]["visibility"] >= 0.5
    names = rig.bone_names
    right = [i for i, n in enumerate(names) if "right" in n.lower() and any(x in n.lower() for x in ("foot", "hand", "leg", "arm"))]
    left = [i for i, n in enumerate(names) if "left" in n.lower() and any(x in n.lower() for x in ("foot", "hand", "leg", "arm"))]
    return float(vis[:, np.isin(d, left)].mean()), float(vis[:, np.isin(d, right)].mean())
for v in views: log(f"{v}: limb-track visibility left {far_vis(v)[0]:.2f} right {far_vis(v)[1]:.2f}")
# 3. solves: single (left) vs joint
import copy
def solve(label, vs):
    vs = copy.deepcopy(vs)
    r1 = solve_ik_views(rig, vs, T, fps, R / f"ik_{label}.bvh", iters=s.ik_iters)
    pass2_inputs(rig, vs, r1, weights=s.pass2_weights, reassign=s.pass2_reassign)
    axes = hinge_axes_from_motion(r1.R_world, rig.parents)
    r2 = solve_ik_views(rig, vs, T, fps, R / f"ik_{label}.bvh", iters=s.ik_iters, hinge_axes=axes, w_hinge=s.hinge_weight)
    ph = gait_phase(rig, motion_vertices(rig, r2.R_world, r2.t_root), front, frames=slice(0, 72))
    log(f"RESULT {label}: per-view reproj px {[round(x['reproj_px_median'], 2) for x in r2.view_stats]}  phase {({k.split('|')[0][2:12]: round(p, 2) for k, p in ph.items()})}")
    return r2, vs, axes
r_single, _, _ = solve("single_left", [tracks[views[0]]])
r_joint, vs_joint, axes = solve("joint_two_view", [tracks[v] for v in views])
# how well does the single-view solve explain the RIGHT panel? (synchronization check: if the panels are not in sync, this is large)
from animagic.stages.fit import lbs
camR = tracks[views[1]]["cams"]; zR = tracks[views[1]]
pred = np.stack([camR.project(rig.arm_to_world(lbs(rig.verts_arm, rig.weights, rig.heads, r_single.R_world[t], r_single.t_root[t])))[zR["vert_idx"]] for t in range(T)])
err = np.linalg.norm(pred - zR["tracks"], axis=2); m = zR["visibility"] >= 0.5
log(f"SYNC CHECK: single-left solve reprojected into the right panel: median {np.median(err[m]):.1f} px (right-panel character height {float(np.ptp(camR.project(rig.verts_world)[:, 1])):.0f} px); per-frame median first/last quarter {np.median([np.median(err[t][m[t]]) for t in range(0, T//4) if m[t].any()]):.1f} / {np.median([np.median(err[t][m[t]]) for t in range(3*T//4, T) if m[t].any()]):.1f} px")
# 4. clean-up + export of the joint solve
cl = cleanup_motion(rig, r_joint, views=vs_joint, T=T, fps=fps, out_bvh=R / "ik_cleanup.bvh", mode=s.cleanup, front=front,
                    solve_kwargs=dict(hinge_axes=axes, w_hinge=s.hinge_weight), log=log)
log(f"clean-up: {({k: (round(v, 3) if isinstance(v, float) else v) for k, v in cl['stats'].items()})}")
out_bvh = R / "anim.bvh"; bvhlib.write(build_bvh(rig, cl["R_world"], cl["t_all"], fps), out_bvh)
ex = export_skeletal(s, Path("runs/fox/rig/rigged.glb"), out_bvh, R / "export", preview=True, bake_npz=R / "export" / "bake.npz",
                     camera_json=cams_json, camera_view=views[0], follow_root=True)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(halves[views[0]]), "-i", str(R / "export" / "preview.mp4"), "-filter_complex",
                "[0:v]scale=-2:512[a];[1:v]scale=-2:512,setpts=PTS-STARTPTS[b];[a][b]hstack", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-an", str(R / "side_by_side.mp4")], check=True)
log("SPLIT DONE")
