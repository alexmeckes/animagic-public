"""Ground-truth experiment chain for one fox action (side view): solver variants, then tracking-side variants."""
import json, shutil, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.config import Settings
from animagic.validate import validate

action = sys.argv[1]
root = Path("runs/fox/validate")
summary_path = root / f"summary_{action.lower()}_side.json"
summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

def run(label, *, texture="none", speed=1.0, tag=None, copy_gt_from=None, **overrides):
    t0 = time.time()
    s = Settings(**overrides)
    if copy_gt_from is not None and tag:
        dst = root / f"{action.lower()}_side_{tag}"
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("gt.json", "gt_verts.npz", "gt_rotations.npz", "gt_video.mp4", "perfect.json"):
            if (copy_gt_from / f).exists() and not (dst / f).exists():
                shutil.copy(copy_gt_from / f, dst / f)
    try:
        r = validate(s, "fox", action, seconds=4.0, view="side", texture=texture, speed=speed, tag=tag)
        r["label"] = label
        r["minutes"] = round((time.time() - t0) / 60, 1)
        summary[label] = r
        tr, ik = r["tracker"], r["ik_tracked"]
        legs = [b for b in ik["rot_err_by_bone"] if any(k in b.lower() for k in ("leg", "foot", "arm", "hand"))]
        leg_rot = sum(ik["rot_err_by_bone"][b] for b in legs) / max(1, len(legs))
        leg_v = sum(ik["vertex_err_by_bone"].get(b, 0) for b in legs) / max(1, len(legs))
        print(f"RESULT {action} {label:22s} vert {ik['vertex_err']*100:.2f}%  legs {leg_v*100:.2f}%  rot {ik['rot_err_deg_mean']:.1f}  "
              f"legrot {leg_rot:.1f}  pass1 {r['ik_tracked_pass1']['vertex_err']*100:.2f}%  tracker med {tr['median_px']:.2f}px "
              f"vis {tr['visible_fraction']:.2f} jump {tr['jump_fraction']:.3f}  perfect {r['ik_perfect_tracks']['vertex_err']*100:.2f}%  "
              f"({r['minutes']} min)", flush=True)
    except Exception:
        traceback.print_exc()
        summary[label] = {"error": traceback.format_exc()[-2000:]}
    summary_path.write_text(json.dumps(summary, indent=2))

base = root / f"{action.lower()}_side"
run("baseline", pass2_weights="global", pass2_reassign=False)
run("part_weights", pass2_weights="part", pass2_reassign=False)
run("part+reassign", pass2_weights="part", pass2_reassign=True)
run("global+reassign", pass2_weights="global", pass2_reassign=True)
best = min((k for k in ("baseline", "part_weights", "part+reassign", "global+reassign") if "ik_tracked" in summary.get(k, {})),
           key=lambda k: summary[k]["ik_tracked"]["vertex_err"])
bs = summary[best]["solver"]
print(f"best solver variant: {best}", flush=True)
solver = dict(pass2_weights=bs["pass2_weights"], pass2_reassign=bs["pass2_reassign"])
run("crop_track", tag="crop", copy_gt_from=base, track_crop=True, **solver)
run("texture", texture="tracking", **solver)
run("slowmo_x0.5", speed=0.5, **solver)
run("texture+crop", texture="tracking", tag="crop", track_crop=True, copy_gt_from=root / f"{action.lower()}_side_tracking", **solver)
print("CHAIN DONE", action, flush=True)
