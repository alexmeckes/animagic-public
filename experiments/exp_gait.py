"""Gait-structure experiment on the fox GT: side vs elevated side, tracking texture v2 (complementary palette),
safe seeding + colour filter + duplicate rejection, clean-up scoring. One action per process."""
import json, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from animagic.config import Settings
from animagic.validate import validate
action = sys.argv[1]
root = Path("runs/fox/validate")
out = root / f"summary_{action.lower()}_gait.json"
summary = {}
def phase(d):
    vals = [v for v in d.values() if v == v]
    return sum(vals) / len(vals) if vals else float("nan")
def run(label, view, **ov):
    t0 = time.time()
    try:
        r = validate(Settings(**ov), "fox", action, seconds=4.0, view=view, texture="tracking", tag="v2")
        r["label"] = label; r["minutes"] = round((time.time() - t0) / 60, 1); summary[label] = r
        tr, ik, g = r["tracker"], r["ik_tracked"], r["gait"]
        legs = [b for b in ik["rot_err_by_bone"] if any(k in b.lower() for k in ("leg", "foot", "arm", "hand"))]
        leg_v = sum(ik["vertex_err_by_bone"].get(b, 0) for b in legs) / max(1, len(legs))
        cl = r.get("ik_cleaned", {})
        print(f"RESULT {action} {label:10s} vert {ik['vertex_err']*100:.2f}% legs {leg_v*100:.2f}% rot {ik['rot_err_deg_mean']:.1f} | "
              f"phase GT {phase(g['ground_truth']):+.2f} solve {phase(g['ik_tracked']):+.2f} cleaned {phase(g.get('ik_cleaned', {})):+.2f} | "
              f"cleaned vert {cl.get('vertex_err', float('nan'))*100:.2f}% slide {cl.get('cleanup', {}).get('slide_before_pct_diag_per_frame', float('nan')):.2f}->{cl.get('cleanup', {}).get('slide_after_lock', float('nan')):.2f} | "
              f"tracker med {tr['median_px']:.2f}px vis {tr['visible_fraction']:.2f} jump {tr['jump_fraction']:.3f} perfect {r['ik_perfect_tracks']['vertex_err']*100:.2f}% ({r['minutes']} min)", flush=True)
        print("   per-pair phase GT:", {k.split('|')[0][2:12]: round(v, 2) for k, v in g['ground_truth'].items()}, "solve:", {k.split('|')[0][2:12]: round(v, 2) for k, v in g['ik_tracked'].items()}, flush=True)
    except Exception:
        traceback.print_exc(); summary[label] = {"error": traceback.format_exc()[-2000:]}
    out.write_text(json.dumps(summary, indent=2))
run("side", "side")
run("side_high", "side_high")
print("GAIT DONE", action, flush=True)
