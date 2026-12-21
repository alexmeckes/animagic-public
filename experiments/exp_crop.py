"""Re-run the stabilized-crop tracking variant (after the dtype fix) for one action; separate summary file."""
import json, shutil, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.config import Settings
from animagic.validate import validate
action = sys.argv[1]
root = Path("runs/fox/validate")
out = root / f"summary_{action.lower()}_side_crop.json"
base = root / f"{action.lower()}_side"
dst = root / f"{action.lower()}_side_crop"
dst.mkdir(parents=True, exist_ok=True)
for f in ("gt.json", "gt_verts.npz", "gt_rotations.npz", "gt_video.mp4", "perfect.json"):
    if (base / f).exists() and not (dst / f).exists():
        shutil.copy(base / f, dst / f)
t0 = time.time()
try:
    r = validate(Settings(track_crop=True), "fox", action, seconds=4.0, view="side", tag="crop")
    r["label"] = "crop_track"; r["minutes"] = round((time.time() - t0) / 60, 1)
    tr, ik = r["tracker"], r["ik_tracked"]
    legs = [b for b in ik["rot_err_by_bone"] if any(k in b.lower() for k in ("leg", "foot", "arm", "hand"))]
    leg_v = sum(ik["vertex_err_by_bone"].get(b, 0) for b in legs) / max(1, len(legs))
    leg_rot = sum(ik["rot_err_by_bone"][b] for b in legs) / max(1, len(legs))
    print(f"RESULT {action} crop_track             vert {ik['vertex_err']*100:.2f}%  legs {leg_v*100:.2f}%  rot {ik['rot_err_deg_mean']:.1f}  "
          f"legrot {leg_rot:.1f}  pass1 {r['ik_tracked_pass1']['vertex_err']*100:.2f}%  tracker med {tr['median_px']:.2f}px "
          f"vis {tr['visible_fraction']:.2f} jump {tr['jump_fraction']:.3f}  crop {tr.get('crop')}  ({r['minutes']} min)", flush=True)
    out.write_text(json.dumps({"crop_track": r}, indent=2))
except Exception:
    traceback.print_exc()
print("CROP DONE", action, flush=True)
