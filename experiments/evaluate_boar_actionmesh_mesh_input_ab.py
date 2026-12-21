"""Frozen-mesh A/B: same boar video, native mesh input vs video-only transfer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
BOAR = ROOT / "experiments/out/boar_walk"
OUT = BOAR / "actionmesh_mesh_input_ab"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def edges(faces: np.ndarray) -> np.ndarray:
    e = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    return np.unique(np.sort(e, axis=1), axis=0)


def region_strain(motion: np.ndarray, rest: np.ndarray, faces: np.ndarray) -> dict:
    e = edges(faces)
    length = np.linalg.norm(rest[e[:, 0]] - rest[e[:, 1]], axis=1)
    valid = length > 1e-6
    e, length = e[valid], length[valid]
    moved = np.linalg.norm(motion[:, e[:, 0]] - motion[:, e[:, 1]], axis=2)
    ratio = moved / length[None]
    result = {
        "all_edges": {
            "count": len(e),
            "p01": float(np.percentile(ratio, 1)),
            "p99": float(np.percentile(ratio, 99)),
            "max": float(ratio.max()),
        }
    }
    # Geometric patches are a proxy; they are not confirmed anatomical contact sets.
    for end, fore in (("front", True), ("rear", False)):
        patch = (rest[:, 2] < .16) & ((rest[:, 1] < 0) if fore else (rest[:, 1] >= 0))
        selected = patch[e[:, 0]] & patch[e[:, 1]]
        x = ratio[:, selected]
        result[end + "_lower_legs"] = {
            "edges": int(selected.sum()),
            "p01": float(np.percentile(x, 1)) if x.size else None,
            "p99": float(np.percentile(x, 99)) if x.size else None,
            "max": float(x.max()) if x.size else None,
        }
    return result


def render_mask(vertices: np.ndarray, faces: np.ndarray, inverse_camera: np.ndarray, shape: tuple[int, int], ortho_scale: float) -> np.ndarray:
    height, width = shape
    local = vertices @ inverse_camera[:3, :3].T + inverse_camera[:3, 3]
    scale = width / ortho_scale
    projected = np.rint(np.stack((width / 2 + local[:, 0] * scale, height / 2 - local[:, 1] * scale), axis=1)).astype(np.int32)
    mask = np.zeros((height, width), np.uint8)
    for triangle in projected[faces]:
        cv2.fillConvexPoly(mask, triangle, 1)
    return mask.astype(bool)


def frame_stats(source: np.ndarray, render: np.ndarray) -> dict:
    intersection = int(np.logical_and(source, render).sum())
    union = int(np.logical_or(source, render).sum())
    return {"iou": intersection / union if union else 1.0, "source_pixels": int(source.sum()), "render_pixels": int(render.sum())}


def lineart(rgb: np.ndarray, silhouette: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    image = rgb.copy()
    boundary = cv2.morphologyEx(silhouette.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    image[boundary] = color
    return image


def main() -> None:
    original = np.load(BOAR / "original-mesh.npz")
    rest, faces = original["vertices"], original["faces"]
    baseline = np.load(BOAR / "dense/candidate.npz")["vertices"]
    native_trimesh = np.load(OUT / "output/vertices_native.npy")
    native_faces = np.load(OUT / "output/faces_native.npy")
    assert native_trimesh.shape == baseline.shape == (31, len(rest), 3)
    assert np.array_equal(native_faces, faces)
    # The original GLB is Y-up; the saved boar rig and source camera are Z-up.
    native = native_trimesh[:, :, [0, 2, 1]] * np.array([1, -1, 1])[None, None]
    height = float(np.ptp(rest[:, 2]))
    camera = json.loads((BOAR / "source-camera.json").read_text())
    inverse_camera = np.linalg.inv(np.asarray(camera["matrix"]))
    source_masks = []
    baseline_masks = []
    native_masks = []
    baseline_stats = []
    native_stats = []
    for i in range(31):
        rgba = np.asarray(Image.open(BOAR / "recovery/input" / f"{i:04d}.png").convert("RGBA"))
        small = cv2.resize(rgba, (804, 644), interpolation=cv2.INTER_AREA)
        source = small[:, :, 3] > 128
        bm = render_mask(baseline[i], faces, inverse_camera, source.shape, camera["ortho_scale"])
        nm = render_mask(native[i], faces, inverse_camera, source.shape, camera["ortho_scale"])
        source_masks.append(source)
        baseline_masks.append(bm)
        native_masks.append(nm)
        baseline_stats.append(frame_stats(source, bm))
        native_stats.append(frame_stats(source, nm))
    def stats(series: list[dict]) -> dict:
        iou = np.array([x["iou"] for x in series])
        return {"mean_iou_all": float(iou.mean()), "mean_iou_walking_frames_6_30": float(iou[6:].mean()), "min_iou": float(iou.min()), "min_frame": int(iou.argmin()), "per_frame_iou": iou.tolist()}
    def trajectory(motion: np.ndarray) -> dict:
        stride = np.linalg.norm(np.diff(motion, axis=0), axis=2) / height
        acceleration = np.linalg.norm(np.diff(motion, n=2, axis=0), axis=2) / height
        body = rest[:, 2] > .25
        center = motion[:, body].mean(axis=1)
        return {"frame_vertex_step_p95_over_height": float(np.percentile(stride, 95)),
                "frame_vertex_second_difference_p95_over_height": float(np.percentile(acceleration, 95)),
                "body_center_z_range_over_height": float(np.ptp(center[:, 2]) / height),
                "min_z": float(motion[:, :, 2].min()),
                "under_rest_floor_vertex_fraction": float((motion[:, :, 2] < -1e-5).mean())}
    report = {
        "representation": "Native ActionMesh original-topology dense motion compared with saved video-only original-topology transfer; neither dense candidate is skeletal",
        "same_original_mesh_faces": bool(np.array_equal(faces, native_faces)),
        "same_vertex_count": bool(native.shape[1] == len(rest)),
        "opening_max_error_native": float(np.linalg.norm(native[0] - rest, axis=1).max()),
        "opening_max_error_baseline": float(np.linalg.norm(baseline[0] - rest, axis=1).max()),
        "source_fit_camera": "Frozen source-reference orthographic camera, no per-frame alignment; input masks at half resolution; inferred AI-video silhouette, not 3D truth",
        "source_silhouette_iou": {"video_only_transfer": stats(baseline_stats), "native_mesh_input": stats(native_stats)},
        "edge_strain": {"video_only_transfer": region_strain(baseline, rest, faces), "native_mesh_input": region_strain(native, rest, faces)},
        "temporal_and_floor": {"video_only_transfer": trajectory(baseline), "native_mesh_input": trajectory(native)},
        "intercandidate_vertex_distance_p95_over_height": float(np.percentile(np.linalg.norm(native - baseline, axis=2) / height, 95)),
        "limits": "2D source masks and geometry metrics do not establish hidden-side anatomy, physical hoof planting or skeletal fit. The native mode output must be reviewed from opposite views before fitting the SkinTokens rig.",
        "hashes": {str(p.relative_to(ROOT)): sha(p) for p in (BOAR / "source.mp4", BOAR / "original-boar.glb", BOAR / "dense/candidate.npz", OUT / "output/vertices_native.npy", OUT / "output/faces_native.npy", Path(__file__))},
    }
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 25)
    select = (0, 6, 12, 18, 24, 30)
    tile_width, tile_height = 804, 680
    sheet = Image.new("RGB", (tile_width * 3, tile_height * len(select)), "#10131a")
    for row, i in enumerate(select):
        rgba = np.asarray(Image.open(BOAR / "recovery/input" / f"{i:04d}.png").convert("RGBA"))
        small = cv2.resize(rgba, (804, 644), interpolation=cv2.INTER_AREA)[:, :, :3]
        views = (small, lineart(small, baseline_masks[i], (0, 205, 255)), lineart(small, native_masks[i], (255, 55, 105)))
        labels = (f"AI source — frame {i}", f"Video-only + transfer — IoU {baseline_stats[i]['iou']:.3f}", f"Native video+mesh — IoU {native_stats[i]['iou']:.3f}")
        for col, (view, label) in enumerate(zip(views, labels)):
            sheet.paste(Image.fromarray(view), (col * tile_width, row * tile_height + 36))
            ImageDraw.Draw(sheet).text((col * tile_width + 12, row * tile_height + 6), label, font=font, fill="white")
    sheet.save(OUT / "source-silhouette-comparison.jpg", quality=90)
    print(json.dumps({"source_silhouette_iou": report["source_silhouette_iou"], "opening_max_error_native": report["opening_max_error_native"], "intercandidate_vertex_distance_p95_over_height": report["intercandidate_vertex_distance_p95_over_height"]}, indent=2))


if __name__ == "__main__":
    main()
