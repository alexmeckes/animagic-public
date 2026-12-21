"""Real-clip framing (character ~half the frame height): plain vs stabilized-crop tracking, one action."""
import json, shutil, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.config import Settings
from animagic.validate import validate
action = sys.argv[1]; zoom = 0.6
root = Path("runs/fox/validate")
out = root / f"summary_{action.lower()}_side_z{zoom:g}.json"
summary = {}
def run(label, tag=None, copy_from=None, **ov):
    t0 = time.time()
    if copy_from and tag:
        dst = root / f"{action.lower()}_side_z{zoom:g}_{tag}"; dst.mkdir(parents=True, exist_ok=True)
        for f in ("gt.json", "gt_verts.npz", "gt_rotations.npz", "gt_video.mp4", "perfect.json"):
            if (copy_from / f).exists() and not (dst / f).exists(): shutil.copy(copy_from / f, dst / f)
    try:
        r = validate(Settings(**ov), "fox", action, seconds=4.0, view="side", zoom=zoom, tag=tag)
        r["label"] = label; r["minutes"] = round((time.time() - t0) / 60, 1); summary[label] = r
        tr, ik = r["tracker"], r["ik_tracked"]
        legs = [b for b in ik["rot_err_by_bone"] if any(k in b.lower() for k in ("leg", "foot", "arm", "hand"))]
        leg_v = sum(ik["vertex_err_by_bone"].get(b, 0) for b in legs) / max(1, len(legs))
        print(f"RESULT {action} z{zoom:g} {label:14s} vert {ik['vertex_err']*100:.2f}%  legs {leg_v*100:.2f}%  rot {ik['rot_err_deg_mean']:.1f}  "
              f"tracker med {tr['median_px']:.2f}px vis {tr['visible_fraction']:.2f} jump {tr['jump_fraction']:.3f}  char {tr['char_height_px']:.0f}px  "
              f"crop {tr.get('crop') and tr['crop'].get('magnification_xy')}  perfect {r['ik_perfect_tracks']['vertex_err']*100:.2f}%  ({r['minutes']} min)", flush=True)
    except Exception:
        traceback.print_exc(); summary[label] = {"error": traceback.format_exc()[-2000:]}
    out.write_text(json.dumps(summary, indent=2))
run("baseline")
run("crop_track", tag="crop", copy_from=root / f"{action.lower()}_side_z{zoom:g}", track_crop=True)
print("ZOOM DONE", action, flush=True)
