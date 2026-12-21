"""Compare the two saved SkinTokens fits against one fixed boar source camera.

Both candidates use the same original rest mesh, SkinTokens rig, and source
frames. This is a same-clip diagnostic, not an independent contact test.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from evaluate_boar_actionmesh_mesh_input_ab import render_mask, edges

ROOT = Path(__file__).resolve().parents[1]
BOAR = ROOT / "experiments/out/boar_walk"
OUT = BOAR / "actionmesh_mesh_input_ab"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    original = np.load(BOAR / "original-mesh.npz")
    rest, faces = original["vertices"], original["faces"]
    height = float(np.ptp(rest[:, 2]))
    paths = {
        "video_only_transfer_fit": BOAR / "fit/evaluated.npz",
        "native_mesh_input_fit": OUT / "fit/evaluated.npz",
    }
    candidates = {name: np.load(path) for name, path in paths.items()}
    for name, data in candidates.items():
        assert data["vertices"].shape == (31, len(rest), 3), name
        assert np.array_equal(data["faces"], faces), name
        assert np.linalg.norm(data["vertices"][0] - rest, axis=1).max() < 1e-5, name
    camera = json.loads((BOAR / "source-camera.json").read_text())
    inverse = np.linalg.inv(np.asarray(camera["matrix"]))
    source_masks = [
        cv2.resize(np.asarray(Image.open(BOAR / "recovery/input" / f"{i:04d}.png").convert("RGBA")),
                   (804, 644), interpolation=cv2.INTER_AREA)[:, :, 3] > 128
        for i in range(31)
    ]
    all_edges = edges(faces)
    length = np.linalg.norm(rest[all_edges[:, 0]] - rest[all_edges[:, 1]], axis=1)
    all_edges, length = all_edges[length > 1e-6], length[length > 1e-6]
    # Four conservative rest-pose hoof patches. These are geometry diagnostics,
    # not claimed stance labels or automatically inferred animal anatomy.
    patches = {}
    for end, front in (("front", True), ("rear", False)):
        for side, left in (("left", True), ("right", False)):
            patches[end + "_" + side] = (rest[:, 2] < .07) & ((rest[:, 1] < 0) if front else (rest[:, 1] >= 0)) & ((rest[:, 0] < 0) if left else (rest[:, 0] >= 0))
    report = {
        "comparison": "Frozen video-only transfer versus native video+mesh; each independently fitted to the same fixed SkinTokens rig and original mesh",
        "camera": "Frozen source-reference orthographic camera, no per-frame alignment",
        "contact_status": "unknown; no observed ground/contact labels",
        "patches": "Rest vertices z<0.07, split into four by x/y sign; geometric hoof proxies only",
        "candidates": {},
        "hashes": {str(path.relative_to(ROOT)): sha(path) for path in [*paths.values(), Path(__file__)]},
    }
    masks = {}
    for name, data in candidates.items():
        motion, target = data["vertices"], data["target"]
        rendered = [render_mask(motion[i], faces, inverse, (644, 804), camera["ortho_scale"]) for i in range(31)]
        masks[name] = rendered
        iou = np.array([np.logical_and(source_masks[i], rendered[i]).sum() /
                        np.logical_or(source_masks[i], rendered[i]).sum() for i in range(31)])
        ratio = np.linalg.norm(motion[:, all_edges[:, 0]] - motion[:, all_edges[:, 1]], axis=2) / length[None]
        candidate = {
            "source_silhouette_iou_mean_all": float(iou.mean()),
            "source_silhouette_iou_mean_frames_6_30": float(iou[6:].mean()),
            "source_silhouette_iou_per_frame": iou.tolist(),
            "surface_target_p95_over_height": float(np.percentile(np.linalg.norm(motion-target, axis=2)/height, 95)),
            "all_edge_ratio_p01_p99": [float(np.percentile(ratio, q)) for q in (1, 99)],
            "all_edge_ratio_max": float(ratio.max()),
            "vertex_step_p95_over_height": float(np.percentile(np.linalg.norm(np.diff(motion, axis=0), axis=2)/height, 95)),
            "vertex_second_diff_p95_over_height": float(np.percentile(np.linalg.norm(np.diff(motion, n=2, axis=0), axis=2)/height, 95)),
            "min_vertex_z": float(motion[:, :, 2].min()),
            "fraction_vertices_below_rest_floor": float((motion[:, :, 2] < -1e-5).mean()),
            "hoof_proxies": {},
        }
        for patch_name, patch in patches.items():
            selected = patch[all_edges[:, 0]] & patch[all_edges[:, 1]]
            region = ratio[:, selected]
            centers = motion[:, patch].mean(axis=1)
            candidate["hoof_proxies"][patch_name] = {
                "vertices": int(patch.sum()), "edges": int(selected.sum()),
                "edge_ratio_p01_p99": [float(np.percentile(region, q)) for q in (1, 99)],
                "edge_ratio_max": float(region.max()),
                "center_z_min_max": [float(centers[:, 2].min()), float(centers[:, 2].max())],
                "center_path_xy_over_height": float(np.linalg.norm(np.diff(centers[:, :2], axis=0), axis=1).sum()/height),
                "center_step_xy_p95_over_height": float(np.percentile(np.linalg.norm(np.diff(centers[:, :2], axis=0), axis=1)/height, 95)),
                "target_p95_over_height": float(np.percentile(np.linalg.norm(motion[:, patch]-target[:, patch], axis=2)/height, 95)),
            }
        report["candidates"][name] = candidate
    (OUT / "fit-comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 25)
    frames = (0, 6, 12, 18, 24, 30)
    sheet = Image.new("RGB", (3*804, len(frames)*680), "#10131a")
    colors = {"video_only_transfer_fit": (0, 205, 255), "native_mesh_input_fit": (255, 55, 105)}
    for row, i in enumerate(frames):
        rgb = cv2.resize(np.asarray(Image.open(BOAR / "recovery/input" / f"{i:04d}.png").convert("RGB")),
                         (804, 644), interpolation=cv2.INTER_AREA)
        for col, name in enumerate(("source", *paths)):
            tile = rgb.copy()
            if name != "source":
                boundary = cv2.morphologyEx(masks[name][i].astype(np.uint8), cv2.MORPH_GRADIENT,
                                            np.ones((3, 3), np.uint8)).astype(bool)
                tile[boundary] = colors[name]
            sheet.paste(Image.fromarray(tile), (col*804, row*680+36))
            label = f"AI source frame {i}" if name == "source" else f"{name} IoU {report['candidates'][name]['source_silhouette_iou_per_frame'][i]:.3f}"
            ImageDraw.Draw(sheet).text((col*804+12, row*680+6), label, font=font, fill="white")
    sheet.save(OUT / "fit-source-silhouette-comparison.jpg", quality=90)
    print(json.dumps({name: {k: v for k, v in result.items() if k not in ("hoof_proxies", "source_silhouette_iou_per_frame")}
                      for name, result in report["candidates"].items()}, indent=2))


if __name__ == "__main__":
    main()
