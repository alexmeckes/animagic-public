"""Minimal BVH reader/writer and forward kinematics.

numpy-only on purpose: this module is imported both by the orchestrator and by
scripts running inside Blender's bundled Python.

Conventions
-----------
* Channel rotations compose in listed order: ``CHANNELS 3 Zrotation Xrotation Yrotation``
  means ``R = Rz @ Rx @ Ry`` (column vectors).
* Position channels are treated as the joint's absolute local position, replacing
  OFFSET (this is what Blender's importer/exporter do). ``position_mode="offset"``
  adds them to OFFSET instead.
* ``forward_kinematics`` returns world-space joint positions and rotation matrices.
  For a BVH exported from a rest pose, the world rotation of a joint is exactly the
  delta rotation from rest, which is what ``apply_bvh.py`` needs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROT_CHANNELS = {"Xrotation": 0, "Yrotation": 1, "Zrotation": 2}
POS_CHANNELS = {"Xposition": 0, "Yposition": 1, "Zposition": 2}


@dataclass
class Joint:
    name: str
    offset: np.ndarray
    channels: list[str]
    parent: int | None
    children: list[int] = field(default_factory=list)
    end_site: bool = False
    chan_start: int = 0


@dataclass
class Bvh:
    joints: list[Joint]
    frame_time: float
    motion: np.ndarray  # (T, C)

    @property
    def fps(self) -> float:
        return 1.0 / self.frame_time

    @property
    def n_frames(self) -> int:
        return int(self.motion.shape[0])

    @property
    def n_channels(self) -> int:
        return sum(len(j.channels) for j in self.joints)

    def real_joints(self) -> list[int]:
        return [i for i, j in enumerate(self.joints) if not j.end_site]

    def index(self, name: str) -> int | None:
        for i, j in enumerate(self.joints):
            if j.name == name:
                return i
        return None

    def rest_positions(self) -> np.ndarray:
        """World-space joint positions with all channels zero (accumulated offsets)."""
        pos = np.zeros((len(self.joints), 3))
        for i, j in enumerate(self.joints):
            pos[i] = j.offset if j.parent is None else pos[j.parent] + j.offset
        return pos


def assign_channel_starts(joints: list[Joint]) -> int:
    c = 0
    for j in joints:
        j.chan_start = c
        c += len(j.channels)
    return c


def parse(text: str) -> Bvh:
    text = text.replace("{", "\n{\n").replace("}", "\n}\n")
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln]
    if not lines or lines[0].upper() != "HIERARCHY":
        raise ValueError("not a BVH file (missing HIERARCHY)")
    joints: list[Joint] = []
    stack: list[int] = []
    i = 1
    while i < len(lines):
        ln = lines[i]
        up = ln.upper()
        if up.startswith("ROOT ") or up.startswith("JOINT "):
            name = ln.split(None, 1)[1].strip()
            parent = stack[-1] if stack else None
            joints.append(Joint(name=name, offset=np.zeros(3), channels=[], parent=parent))
            idx = len(joints) - 1
            if parent is not None:
                joints[parent].children.append(idx)
            stack.append(idx)
        elif up.startswith("END SITE"):
            parent = stack[-1]
            joints.append(Joint(name=joints[parent].name + "_end", offset=np.zeros(3),
                                channels=[], parent=parent, end_site=True))
            idx = len(joints) - 1
            joints[parent].children.append(idx)
            stack.append(idx)
        elif up.startswith("OFFSET"):
            joints[stack[-1]].offset = np.array([float(x) for x in ln.split()[1:4]], dtype=np.float64)
        elif up.startswith("CHANNELS"):
            parts = ln.split()
            n = int(parts[1])
            joints[stack[-1]].channels = parts[2:2 + n]
        elif ln == "{":
            pass
        elif ln == "}":
            stack.pop()
        elif up == "MOTION":
            i += 1
            break
        i += 1
    n_ch = assign_channel_starts(joints)
    frame_time = 1.0 / 30.0
    while i < len(lines):
        up = lines[i].upper()
        if up.startswith("FRAMES:"):
            i += 1
        elif up.startswith("FRAME TIME:"):
            frame_time = float(lines[i].split(":", 1)[1])
            i += 1
        else:
            break
    rows = []
    for k in range(i, len(lines)):
        vals = lines[k].split()
        if not vals:
            continue
        rows.append([float(x) for x in vals])
    motion = np.array(rows, dtype=np.float64) if rows else np.zeros((0, n_ch))
    if motion.ndim == 2 and motion.shape[1] != n_ch:
        raise ValueError(f"BVH motion has {motion.shape[1]} channels, hierarchy declares {n_ch}")
    return Bvh(joints=joints, frame_time=frame_time, motion=motion)


def load(path: str | Path) -> Bvh:
    return parse(Path(path).read_text())


def write(bvh: Bvh, path: str | Path) -> None:
    lines: list[str] = ["HIERARCHY"]

    def rec(idx: int, depth: int) -> None:
        j = bvh.joints[idx]
        ind = "  " * depth
        ox, oy, oz = (float(v) for v in j.offset)
        if j.end_site:
            lines.extend([f"{ind}End Site", f"{ind}{{", f"{ind}  OFFSET {ox:.6f} {oy:.6f} {oz:.6f}", f"{ind}}}"])
            return
        kw = "ROOT" if j.parent is None else "JOINT"
        lines.extend([f"{ind}{kw} {j.name}", f"{ind}{{", f"{ind}  OFFSET {ox:.6f} {oy:.6f} {oz:.6f}",
                      f"{ind}  CHANNELS {len(j.channels)} {' '.join(j.channels)}"])
        for c in j.children:
            rec(c, depth + 1)
        lines.append(f"{ind}}}")

    for r, j in enumerate(bvh.joints):
        if j.parent is None:
            rec(r, 0)
    lines.append("MOTION")
    lines.append(f"Frames: {bvh.n_frames}")
    lines.append(f"Frame Time: {bvh.frame_time:.8f}")
    for row in bvh.motion:
        lines.append(" ".join(f"{v:.6f}" for v in row))
    Path(path).write_text("\n".join(lines) + "\n")


def rot_axis(axis: int, deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def channel_rotation(channels: list[str], values: np.ndarray) -> np.ndarray:
    R = np.eye(3)
    for ch, v in zip(channels, values):
        if ch in ROT_CHANNELS:
            R = R @ rot_axis(ROT_CHANNELS[ch], float(v))
    return R


def forward_kinematics(bvh: Bvh, position_mode: str = "absolute") -> tuple[np.ndarray, np.ndarray]:
    """Return world positions (T, J, 3) and world rotations (T, J, 3, 3) for every joint."""
    T, J = bvh.n_frames, len(bvh.joints)
    pos = np.zeros((T, J, 3))
    rot = np.tile(np.eye(3), (T, J, 1, 1))
    for t in range(T):
        row = bvh.motion[t]
        for ji, j in enumerate(bvh.joints):
            vals = row[j.chan_start:j.chan_start + len(j.channels)]
            local_pos = j.offset.copy()
            has_pos = False
            p = np.zeros(3)
            for ch, v in zip(j.channels, vals):
                if ch in POS_CHANNELS:
                    p[POS_CHANNELS[ch]] = v
                    has_pos = True
            if has_pos:
                local_pos = p if position_mode == "absolute" else j.offset + p
            Rl = channel_rotation(j.channels, vals)
            if j.parent is None:
                rot[t, ji] = Rl
                pos[t, ji] = local_pos
            else:
                Rp = rot[t, j.parent]
                rot[t, ji] = Rp @ Rl
                pos[t, ji] = pos[t, j.parent] + Rp @ local_pos
    return pos, rot


def summary(bvh: Bvh) -> dict:
    return {
        "joints": len(bvh.real_joints()),
        "frames": bvh.n_frames,
        "fps": bvh.fps,
        "root": next((j.name for j in bvh.joints if j.parent is None), None),
    }
