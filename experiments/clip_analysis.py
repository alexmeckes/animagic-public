"""Per-part reprojection error and paw swing (tracks vs solve) for a fox concept run. usage: clip_analysis.py <run_dir> <label>"""
from pathlib import Path
import sys, json, glob
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.config import Settings
from animagic.blender_runner import run_script
F, label = sys.argv[1], sys.argv[2]
S = "experiments/out"
tr = np.load(f"{F}/track/clip_00/tracks.npz")
T = tr["tracks"].shape[0]
proj_path = f"{S}/proj_{label}.npz"
run_script(Settings(), "project_vertices", input=glob.glob(f"{F}/skeletal/*.glb")[0], cameras="runs/fox/rig/turnaround/cameras.json",
           view="side", out=proj_path, frames=",".join(str(f) for f in range(1, T + 1)))
pj = np.load(proj_path)
rig = np.load("runs/fox/rig/rig_data.npz", allow_pickle=True); names = json.loads(str(rig["bone_names"])); W = rig["weights"]
tracks = tr["tracks"].astype(float); vis = tr["visibility"].astype(float); vid = tr["vert_idx"].astype(int)
sol = pj["pixels"][:, vid]
err = np.linalg.norm(sol - tracks, axis=-1); m = vis > 0.5
bone = W.argmax(1)[vid]
def grp(n):
    n = n.lower()
    if "hand" in n or "forearm" in n or "upperarm" in n: return "front legs"
    if "leg" in n or "foot" in n: return "hind legs"
    if "head" in n or "neck" in n: return "head/neck"
    if "tail" in n: return "tail"
    return "body"
g = np.array([grp(names[b]) for b in bone])
out = {"label": label, "overall_median_px": float(np.median(err[m])), "parts": {}}
for k in ["body", "head/neck", "front legs", "hind legs", "tail"]:
    sel = (g == k)[None, :] & m
    out["parts"][k] = {"median_px": float(np.median(err[sel])), "p90_px": float(np.percentile(err[sel], 90)),
                       "visible_fraction_trot": float(m[:72][:, g == k].mean())}
body = g == "body"
def amp(P, sel, f0=0, f1=72):
    vals = []
    for i in np.where(sel)[0]:
        ok = m[f0:f1, i]
        if ok.sum() < 20: continue
        x = P[f0:f1, i, 0] - np.nanmedian(P[f0:f1][:, body, 0], axis=1)
        vals.append(np.ptp(x[ok]))
    return float(np.median(vals)) if vals else float("nan")
for k, sel in [("front paws", np.array(["hand" in names[b].lower() for b in bone])), ("hind paws", np.array(["foot" in names[b].lower() for b in bone]))]:
    out[k] = {"video_swing_px": amp(tracks, sel), "solved_swing_px": amp(sol, sel)}
print(json.dumps(out, indent=1))
json.dump(out, open(f"{S}/analysis_{label}.json", "w"), indent=1)
