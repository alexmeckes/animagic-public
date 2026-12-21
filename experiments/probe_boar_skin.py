"""Check isolated hoof/leg articulation on the actual SkinTokens binding."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.rig import load_rig

CASE = ROOT / "experiments/out/boar_walk"
rig = load_rig(CASE / "skintokens/rig-data.npz")
x = rig.verts_world
edges = np.unique(np.sort(np.concatenate([rig.faces[:, [0, 1]], rig.faces[:, [1, 2]], rig.faces[:, [2, 0]]]), axis=1), axis=0)
rest_length = np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
valid = rest_length > 1e-7
edges, rest_length = edges[valid], rest_length[valid]
results = {}
for name, root_name, side, fore in [
    ("front_right", "bone_13", -1, -1),
    ("front_left", "bone_9", 1, -1),
    ("hind_left", "bone_17", 1, 1),
    ("hind_right", "bone_21", -1, 1),
]:
    joint = rig.bone_names.index(root_name)
    affected = [joint]
    for i in range(joint + 1, rig.n_bones):
        if rig.parents[i] in affected:
            affected.append(i)
    fraction = rig.weights[:, affected].sum(1)
    pivot = rig.heads[joint]
    rot = Rotation.from_rotvec([np.deg2rad(30), 0, 0]).as_matrix()
    moved = x + fraction[:, None] * ((x - pivot) @ rot.T + pivot - x)
    own = (x[:, 0] * side > .03) & (x[:, 1] * fore > .03) & (x[:, 2] < .16)
    other = (x[:, 0] * -side > .03) & (x[:, 2] < .16)
    edge_near = (own[edges[:, 0]] | own[edges[:, 1]])
    ratio = np.linalg.norm(moved[edges[:, 0]] - moved[edges[:, 1]], axis=1) / rest_length
    results[name] = {
        "joint": root_name, "degrees": 30, "own_hoof_vertices": int(own.sum()),
        "own_hoof_displacement_max": float(np.linalg.norm(moved[own] - x[own], axis=1).max()),
        "opposite_hoof_displacement_max": float(np.linalg.norm(moved[other] - x[other], axis=1).max()),
        "own_region_edge_ratio_p01_p99": np.percentile(ratio[edge_near], [1, 99]).tolist(),
        "own_region_edge_ratio_max": float(ratio[edge_near].max()),
    }
report = {
    "representation": "30-degree isolated distal bend of each actual generated SkinTokens leg; frozen skin weights",
    "results": results,
    "limits": "Static isolated probes only; no claim about simultaneous walk poses, contacts or source motion.",
    "hashes": {"rig-data.npz": hashlib.sha256((CASE / "skintokens/rig-data.npz").read_bytes()).hexdigest()},
}
(CASE / "skintokens/isolated-probes.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
