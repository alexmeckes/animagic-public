"""Bundle everything a remote solve needs into one .npz."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..camera import PinholeCamera
from ..rig import RigData


def write_bundle(path: Path, rig: RigData, cam: PinholeCamera, views: list[dict], T: int, fps: float, settings: dict,
                 prior: np.ndarray | None = None, masks: np.ndarray | None = None, mask_fmap: np.ndarray | None = None) -> Path:
    arrays = dict(rig_verts_world=rig.verts_world.astype(np.float32), rig_verts_arm=rig.verts_arm.astype(np.float32),
                  rig_faces=rig.faces.astype(np.int32), rig_weights=rig.weights.astype(np.float32), rig_heads=rig.heads,
                  rig_tails=rig.tails, rig_rest_rot=rig.rest_rot, rig_parents=rig.parents, rig_arm_world=rig.arm_world)
    for k, v in enumerate(views):
        arrays[f"v{k}_idx"] = np.asarray(v["vert_idx"]); arrays[f"v{k}_tracks"] = np.asarray(v["tracks"], np.float32)
        arrays[f"v{k}_vis"] = np.asarray(v["visibility"], np.float32); arrays[f"v{k}_fmap"] = np.asarray(v.get("frame_map", np.arange(v["tracks"].shape[0])))
    if prior is not None:
        arrays["prior"] = np.asarray(prior, np.float32)
    if masks is not None:
        arrays["masks"] = np.asarray(masks, np.float16)
        arrays["mask_fmap"] = np.asarray(mask_fmap if mask_fmap is not None else np.arange(masks.shape[0]))
    meta = {"bone_names": rig.bone_names, "camera": {"R_wc": cam.R_wc.tolist(), "t_wc": cam.t_wc.tolist(), "f_px": cam.f_px, "cx": cam.cx,
                                                      "cy": cam.cy, "width": cam.width, "height": cam.height},
            "n_views": len(views), "T": int(T), "fps": float(fps), "settings": settings}
    np.savez_compressed(path, meta=np.str_(json.dumps(meta)), **arrays)
    return path
