"""Turn the chosen tier into deliverables via Blender."""
from __future__ import annotations

from pathlib import Path

from ..blender_runner import run_script
from ..config import Settings


def export_skeletal(settings: Settings, rigged_glb: Path, bvh: Path, out_dir: Path, *, preview: bool = True,
                    bake_npz: Path | None = None, log_dir: Path | None = None, camera_json: Path | None = None,
                    camera_view: str = "three_quarter", follow_root: bool = False, loop: bool = False,
                    preview_ground_z: float | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_glb = out_dir / "animated.glb"
    prev = out_dir / "preview.mp4" if preview else None
    res = run_script(settings, "apply_bvh", log_path=(log_dir / "apply_bvh.log") if log_dir else None,
                     input=str(rigged_glb), bvh=str(bvh), out=str(out_glb), bake_npz=str(bake_npz) if bake_npz else None,
                     preview=str(prev) if prev else None, preview_size=settings.preview_size,
                     camera_json=str(camera_json) if camera_json else None, camera_view=camera_view,
                     follow_root=follow_root, loop=loop, preview_ground_z=preview_ground_z)
    return res


def export_vertex_cache(settings: Settings, rigged_glb: Path, cache_npz: Path, out_dir: Path, *, preview: bool = True,
                        with_glb: bool = True, log_dir: Path | None = None, camera_json: Path | None = None,
                        camera_view: str = "three_quarter") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    prev = out_dir / "preview.mp4" if preview else None
    res = run_script(settings, "apply_vertex_cache", log_path=(log_dir / "apply_vertex_cache.log") if log_dir else None,
                     input=str(rigged_glb), cache=str(cache_npz), out_abc=str(out_dir / "animated.abc"),
                     out_glb=str(out_dir / "animated.glb") if with_glb else None,
                     preview=str(prev) if prev else None, preview_size=settings.preview_size,
                     camera_json=str(camera_json) if camera_json else None, camera_view=camera_view)
    return res
