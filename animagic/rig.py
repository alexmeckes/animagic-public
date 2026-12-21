"""Rig data exported by blender/export_rig_data.py."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class RigData:
    verts_world: np.ndarray   # (V,3) rest, Blender world space (z-up)
    verts_arm: np.ndarray     # (V,3) rest, armature space
    faces: np.ndarray         # (F,3)
    weights: np.ndarray       # (V,B) normalized
    heads: np.ndarray         # (B,3) armature space
    tails: np.ndarray         # (B,3)
    rest_rot: np.ndarray      # (B,3,3)
    parents: np.ndarray       # (B,) int, -1 for roots
    arm_world: np.ndarray     # (4,4)
    bone_names: list[str]
    objects: list[dict]

    @property
    def n_bones(self) -> int:
        return len(self.bone_names)

    @property
    def diag(self) -> float:
        v = self.verts_arm
        return float(np.linalg.norm(v.max(0) - v.min(0)))

    def world_to_arm(self, v: np.ndarray) -> np.ndarray:
        inv = np.linalg.inv(self.arm_world)
        return v @ inv[:3, :3].T + inv[:3, 3]

    def arm_to_world(self, v: np.ndarray) -> np.ndarray:
        m = self.arm_world
        return v @ m[:3, :3].T + m[:3, 3]


def load_rig(path: str | Path) -> RigData:
    with np.load(path, allow_pickle=False) as z:
        return RigData(
            verts_world=z["verts_world"].astype(np.float64), verts_arm=z["verts_arm"].astype(np.float64),
            faces=z["faces"], weights=z["weights"].astype(np.float64), heads=z["heads"], tails=z["tails"],
            rest_rot=z["rest_rot"], parents=z["parents"], arm_world=z["arm_world"],
            bone_names=json.loads(str(z["bone_names"])), objects=json.loads(str(z["objects"])),
        )


# ----------------------------------------------------------------------------- left/right structure
_LR_WORDS = [("left", "right"), ("right", "left"), ("Left", "Right"), ("Right", "Left"), ("LEFT", "RIGHT"), ("RIGHT", "LEFT")]


def mirror_name(name: str) -> str | None:
    """The name a bone's mirror-image bone would have (Left<->Right, L<->R tokens), or None if the name has no side."""
    for a, b in _LR_WORDS:
        if a in name:
            return name.replace(a, b, 1)
    parts = re.split(r"([._\-])", name)
    for i, tok in enumerate(parts):
        if tok in ("l", "r", "L", "R") and (i == 0 or parts[i - 1] in "._-") and (i == len(parts) - 1 or parts[i + 1] in "._-"):
            swap = {"l": "r", "r": "l", "L": "R", "R": "L"}[tok]
            return "".join(parts[:i] + [swap] + parts[i + 1:])
    return None


def mirror_pairs(names: list[str], heads: np.ndarray | None = None, tol: float = 0.06) -> dict[int, int]:
    """Bone index -> index of its mirror-image bone. Names first (Left/Right, L/R tokens); bones without a side in
    their name are paired geometrically when `heads` (B,3) is given: reflect across the body's symmetry plane (the
    axis, x or y, whose reflection maps heads onto heads best) and take mutual nearest neighbours within tol x bbox."""
    pairs: dict[int, int] = {}
    index = {n: i for i, n in enumerate(names)}
    for i, n in enumerate(names):
        m = mirror_name(n)
        if m is not None and m in index and index[m] != i:
            pairs[i] = index[m]
    if heads is not None and len(pairs) < len(names) - 1:
        h = np.asarray(heads, dtype=np.float64)
        span = float(np.linalg.norm(h.max(0) - h.min(0))) or 1.0
        best = None
        for axis in (0, 1):
            refl = h.copy()
            refl[:, axis] = 2 * h[:, axis].mean() - h[:, axis]
            d = np.linalg.norm(refl[:, None] - h[None], axis=2)
            nn = d.argmin(1)
            score = float(np.median(d[np.arange(len(h)), nn]))
            if best is None or score < best[0]:
                best = (score, nn, d)
        _, nn, d = best
        for i in range(len(names)):
            if i in pairs:
                continue
            j = int(nn[i])
            if j != i and nn[j] == i and d[i, j] < tol * span:
                pairs[i] = j
    return pairs


def side_of(names: list[str], heads: np.ndarray, pairs: dict[int, int]) -> np.ndarray:
    """+1 / -1 for the two sides of each mirrored pair (0 for midline bones): the sign of the head coordinate along the
    axis that separates the pair."""
    side = np.zeros(len(names), int)
    for i, j in pairs.items():
        if side[i] or side[j]:
            continue
        axis = int(np.argmax(np.abs(heads[i] - heads[j])))
        side[i], side[j] = (1, -1) if heads[i][axis] > heads[j][axis] else (-1, 1)
    return side
