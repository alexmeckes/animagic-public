"""Split-screen follow-up: lag search for the right panel, joint two-pass solve, clean-up, export."""
import json, sys, subprocess, copy
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.config import Settings
from animagic.camera import PinholeCamera
from animagic.rig import load_rig
from animagic.stages.ik import solve_ik_views, pass2_inputs, hinge_axes_from_motion
from animagic.stages.cleanup import cleanup_motion, gait_phase, motion_vertices
from animagic.stages.fit import build_bvh
from animagic.stages.export import export_skeletal
from animagic import bvh as bvhlib
def log(m): print(f"[split] {m}", flush=True)
s = Settings(); R = Path("runs/fox/split"); TA = Path("runs/fox/rig/turnaround_split")
cams = json.load(open(TA / "cameras.json")); front = np.asarray(cams["front"], float)
rig = load_rig("runs/fox/rig/rig_data.npz"); views = ["side_high", "three_quarter_right"]
tracks = {}
for v in views:
    z = np.load(R / "track" / v / "tracks.npz")
    tracks[v] = dict(cams=PinholeCamera.from_blender(cams["cameras"][v]), vert_idx=z["vert_idx"], tracks=z["tracks"].astype(np.float64),
                     visibility=z["visibility"].astype(np.float64), learn_camera=False)
fps = float(np.load(R / "track" / views[0] / "tracks.npz")["fps"])
Tfull = min(v["tracks"].shape[0] for v in tracks.values())
def make_views(lag, T):
    """Right panel shifted by `lag` frames: right frame f shows the same instant as left frame f + lag."""
    L = copy.deepcopy(tracks[views[0]]); Rv = copy.deepcopy(tracks[views[1]])
    L["tracks"], L["visibility"], L["frame_map"] = L["tracks"][:T], L["visibility"][:T], np.arange(T)
    if lag >= 0:
        Rv["tracks"], Rv["visibility"] = Rv["tracks"][:T - lag], Rv["visibility"][:T - lag]
        Rv["frame_map"] = np.arange(T - lag) + lag
    else:
        Rv["tracks"], Rv["visibility"] = Rv["tracks"][-lag:T], Rv["visibility"][-lag:T]
        Rv["frame_map"] = np.arange(T + lag)
    return [L, Rv]
# lag search on the trot (first 96 frames), pass 1 only, fewer iterations
best = None
for lag in (-6, -3, 0, 3, 6, 9):
    vs = make_views(lag, 96)
    r = solve_ik_views(rig, vs, 96, fps, R / "ik_lagsearch.bvh", iters=150)
    res = [round(x["reproj_px_median"], 2) for x in r.view_stats]
    log(f"LAG {lag:+d}: per-view reproj {res}  mean {np.mean(res):.2f}")
    if best is None or np.mean(res) < best[1]:
        best = (lag, float(np.mean(res)))
lag = best[0]; log(f"best lag {lag:+d} frames")
# full joint two-pass solve with the best lag
T = Tfull
vs = make_views(lag, T)
r1 = solve_ik_views(rig, vs, T, fps, R / "ik_joint.bvh", iters=s.ik_iters)
pass2_inputs(rig, vs, r1, weights=s.pass2_weights, reassign=s.pass2_reassign)
axes = hinge_axes_from_motion(r1.R_world, rig.parents)
r2 = solve_ik_views(rig, vs, T, fps, R / "ik_joint.bvh", iters=s.ik_iters, hinge_axes=axes, w_hinge=s.hinge_weight)
ph = gait_phase(rig, motion_vertices(rig, r2.R_world, r2.t_root), front, frames=slice(0, 72))
log(f"RESULT joint lag {lag:+d}: per-view reproj {[round(x['reproj_px_median'], 2) for x in r2.view_stats]}  phase {({k.split('|')[0][2:12]: round(p, 2) for k, p in ph.items()})}")
cl = cleanup_motion(rig, r2, views=vs, T=T, fps=fps, out_bvh=R / "ik_cleanup.bvh", mode=s.cleanup, front=front, solve_kwargs=dict(hinge_axes=axes, w_hinge=s.hinge_weight), log=log)
log(f"clean-up: slide {cl['stats'].get('slide_before_pct_diag_per_frame'):.2f} -> {cl['stats'].get('slide_after_lock'):.2f}  travel {cl['stats'].get('travel_diag'):.2f} diag")
bvhlib.write(build_bvh(rig, cl["R_world"], cl["t_all"], fps), R / "anim.bvh")
export_skeletal(s, Path("runs/fox/rig/rigged.glb"), R / "anim.bvh", R / "export", preview=True, bake_npz=R / "export" / "bake.npz",
                camera_json=TA / "cameras.json", camera_view=views[0], follow_root=True)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(R / "side_high.mp4"), "-i", str(R / "export" / "preview.mp4"), "-filter_complex",
                "[0:v]scale=-2:512[a];[1:v]scale=-2:512,setpts=PTS-STARTPTS[b];[a][b]hstack", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-an", str(R / "side_by_side.mp4")], check=True)
log("SPLIT DONE")
