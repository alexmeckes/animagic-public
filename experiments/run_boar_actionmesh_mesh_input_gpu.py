"""One frozen ActionMesh {video + original mesh} -> 4D boar comparison.

This is an isolated experiment, not the current skeletal delivery route.
It reads the same 31 masked frames used by the video-only boar recovery.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from actionmesh.io.mesh_io import load_glb, save_deformation
from actionmesh.io.video_input import load_frames
from actionmesh.pipeline_with_3d import ActionMeshPipelineWithMeshInput
from pytorch3d.ops import sample_farthest_points

ROOT = Path("/workspace/animagic_actionmesh")
CASE = Path(os.environ["ANIMAGIC_BOAR_MESH_AB_CASE"])


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_record(record: dict) -> None:
    (CASE / "run-record.json").write_text(json.dumps(record, indent=2) + "\n")


def main() -> None:
    assert not (CASE / "run-record.json").exists(), "Reconcile the first attempt; do not resubmit"
    protocol = json.loads((CASE / "protocol.json").read_text())
    assert sha(Path(__file__)) == protocol["worker_sha256"]
    assert sha(CASE / "input" / "original-boar.glb") == protocol["mesh_sha256"]
    assert {p.name: sha(p) for p in sorted((CASE / "input" / "frames").glob("*.png"))} == protocol["frame_hashes"]
    assert sha(ROOT / "source" / "actionmesh" / "pipeline.py") == protocol["baseline_pipeline_sha256"]
    assert {str(p.relative_to(CASE)): sha(p) for p in sorted((CASE / "compat").rglob("*.py"))} == protocol["compat_hashes"]
    assert Path(sample_farthest_points.__code__.co_filename).resolve().is_relative_to(CASE / "compat")
    record = {
        "status": "loading",
        "started": time.time(),
        "seed": protocol["seed"],
        "frames": protocol["frames"],
        "fps": protocol["fps"],
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "mode": "Upstream ActionMeshPipelineWithMeshInput with isolated pure-Torch PyTorch3D sampling compatibility",
        "sampling_backend": str(Path(sample_farthest_points.__code__.co_filename).resolve()),
        "compat_hashes": protocol["compat_hashes"],
        "mesh_sha256": protocol["mesh_sha256"],
        "frame_hashes": protocol["frame_hashes"],
    }
    save_record(record)
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT / "source", text=True,
            capture_output=True, check=False,
        )
        record["source_revision"] = revision.stdout.strip() if revision.returncode == 0 else None
        record["source_revision_status"] = "git commit available" if revision.returncode == 0 else "source tree has no Git metadata; use content hashes"
        record["upstream_hashes"] = {
            rel: sha(ROOT / "source" / rel)
            for rel in ("actionmesh/pipeline.py", "actionmesh/pipeline_with_3d.py", "actionmesh/preprocessing/mesh_processor.py")
        }
        save_record(record)
        frames = load_frames(str(CASE / "input" / "frames"), max_frames=31)
        assert frames.n_frames == protocol["frames"] == 31
        anchor = load_glb(str(CASE / "input" / "original-boar.glb"))
        input_vertices = anchor.vertices.copy()
        input_faces = anchor.faces.copy()
        record["input_mesh"] = {
            "vertices": len(anchor.vertices),
            "faces": len(anchor.faces),
            "visual_type": type(anchor.visual).__name__,
            "bounds": anchor.bounds.tolist(),
        }
        save_record(record)
        pipeline = ActionMeshPipelineWithMeshInput(
            config_name="actionmesh.yaml",
            config_dir=str(ROOT / "source" / "actionmesh" / "configs"),
            dtype=torch.bfloat16,
            lazy_loading=True,
        ).to("cuda")
        assert pipeline.cfg.sliding_window_denoiser == 15
        assert pipeline.cfg.sliding_window_autoencoder == 15
        assert pipeline.cfg.subsampling_level == 1
        record["status"] = "inference"
        save_record(record)
        with torch.inference_mode():
            meshes = pipeline(input=frames, anchor_mesh=anchor, seed=protocol["seed"])
        assert len(meshes) == 31
        vertices = np.stack([m.vertices.astype(np.float32) for m in meshes])
        faces = meshes[0].faces.astype(np.int32)
        assert np.isfinite(vertices).all() and np.array_equal(faces, input_faces)
        assert all(np.array_equal(m.faces, faces) for m in meshes)
        output = CASE / "output"
        output.mkdir(exist_ok=True)
        np.save(output / "vertices_native.npy", vertices)
        np.save(output / "faces_native.npy", faces)
        vp, fp = save_deformation(meshes, output / "deformations")
        record["status"] = "completed_needs_review"
        record["elapsed_seconds"] = time.time() - record["started"]
        record["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
        record["output_mesh"] = {
            "vertices_shape": list(vertices.shape),
            "faces_shape": list(faces.shape),
            "opening_max_displacement": float(np.linalg.norm(vertices[0] - input_vertices, axis=1).max()),
            "deformation_vertices": str(vp.relative_to(CASE)),
            "deformation_faces": str(fp.relative_to(CASE)),
        }
        save_record(record)
        files = [p for p in CASE.rglob("*") if p.is_file() and "input" not in p.relative_to(CASE).parts and p.name != "manifest.json"]
        (CASE / "manifest.json").write_text(json.dumps({str(p.relative_to(CASE)): sha(p) for p in files}, indent=2) + "\n")
    except Exception as exc:
        (CASE / "failure-traceback.txt").write_text(traceback.format_exc())
        record.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        save_record(record)
        raise


if __name__ == "__main__":
    main()
