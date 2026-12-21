"""What else helps the tracker read the character? GT Walk variants; one list of (label, view, texture, zoom) per process."""
import json, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.config import Settings
from animagic.validate import validate
variants = json.loads(sys.argv[1]); action = sys.argv[2] if len(sys.argv) > 2 else "Walk"
root = Path("runs/fox/validate"); out = root / f"summary_{action.lower()}_readability_{abs(hash(sys.argv[1])) % 10000}.json"
summary = {}
def phase(d):
    vals = [v for v in d.values() if v == v]; return sum(vals) / len(vals) if vals else float("nan")
for label, view, texture, zoom in variants:
    t0 = time.time()
    try:
        r = validate(Settings(), "fox", action, seconds=4.0, view=view, texture=texture, zoom=zoom, tag="v2")
        summary[label] = r; tr, ik, g = r["tracker"], r["ik_tracked"], r["gait"]
        legs = [b for b in ik["rot_err_by_bone"] if any(k in b.lower() for k in ("leg", "foot", "arm", "hand"))]
        leg_v = sum(ik["vertex_err_by_bone"].get(b, 0) for b in legs) / max(1, len(legs))
        far = {k: v for k, v in tr["by_bone"].items() if "right" in k.lower() and any(x in k.lower() for x in ("foot", "hand", "leg", "arm"))}
        near = {k: v for k, v in tr["by_bone"].items() if "left" in k.lower() and any(x in k.lower() for x in ("foot", "hand", "leg", "arm"))}
        fv = lambda d: sum(v["visible_fraction"] for v in d.values()) / max(1, len(d))
        print(f"RESULT {action} {label:26s} vert {ik['vertex_err']*100:.2f}% legs {leg_v*100:.2f}% rot {ik['rot_err_deg_mean']:.1f} | phase solve {phase(g['ik_tracked']):+.2f} (GT {phase(g['ground_truth']):+.2f}) | "
              f"tracker med {tr['median_px']:.2f}px jump {tr['jump_fraction']:.3f} vis near-limbs {fv(near):.2f} far-limbs {fv(far):.2f} | perfect {r['ik_perfect_tracks']['vertex_err']*100:.2f}% ({(time.time()-t0)/60:.1f} min)", flush=True)
    except Exception:
        traceback.print_exc(); summary[label] = {"error": traceback.format_exc()[-1500:]}
    out.write_text(json.dumps(summary, indent=2, default=str))
print("READABILITY DONE", flush=True)
