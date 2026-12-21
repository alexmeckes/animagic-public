"""Dispatch one isolated boar ActionMesh video+mesh A/B and stop its GPU."""

from __future__ import annotations

import hashlib
import json
import shlex
import sys
import tarfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from animagic.backends.runpod_backend import RunPodBackend  # noqa: E402
from animagic.config import Settings  # noqa: E402

BOAR = ROOT / "experiments/out/boar_walk"
OUT = BOAR / "actionmesh_mesh_input_ab"
REMOTE = "/workspace/animagic_actionmesh"
CASE = REMOTE + "/cases/boar_mesh_input_ab_stable_20260922"
WORKER = ROOT / "experiments/run_boar_actionmesh_mesh_input_gpu.py"
COMPAT = ROOT / "experiments/p3d_compat_boar"
VERIFY = ROOT / "experiments/verify_boar_p3d_compat.py"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(name: str, value: dict) -> None:
    (OUT / name).write_text(json.dumps(value, indent=2) + "\n")


def retry(fn):
    for attempt in range(12):
        try:
            return fn()
        except (httpx.HTTPError, OSError):
            if attempt == 11:
                raise
            time.sleep(3)


def prepare() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "remote-job.json").exists():
        raise RuntimeError("Existing remote submission must be reconciled; refusing a second inference")
    baseline = json.loads((BOAR / "recovery/protocol.json").read_text())
    frames = sorted((BOAR / "recovery/input").glob("*.png"))
    assert len(frames) == baseline["frames"] == 31
    assert {p.name: sha(p) for p in frames} == baseline["input_hashes"]
    mesh = BOAR / "original-boar.glb"
    protocol = {
        "mode": "upstream ActionMeshPipelineWithMeshInput",
        "seed": baseline["seed"],
        "fps": baseline["fps"],
        "frames": baseline["frames"],
        "frame_hashes": baseline["input_hashes"],
        "mesh_sha256": sha(mesh),
        "source_video_sha256": sha(BOAR / "source.mp4"),
        "worker_sha256": sha(WORKER),
        "baseline_pipeline_sha256": baseline["pipeline_sha256"],
        "baseline_recovery_sha256": sha(BOAR / "recovery/output/deformations_vertices.npy"),
        "compat_hashes": {"compat/" + str(p.relative_to(COMPAT)): sha(p) for p in sorted(COMPAT.rglob("*.py"))},
        "sampler_validation_sha256": sha(VERIFY),
    }
    write("protocol.json", protocol)
    bundle = OUT / "input.tar.gz"
    with tarfile.open(bundle, "w:gz") as tar:
        for frame in frames:
            tar.add(frame, arcname="input/frames/" + frame.name)
        tar.add(mesh, arcname="input/original-boar.glb")
        tar.add(OUT / "protocol.json", arcname="protocol.json")
        tar.add(WORKER, arcname="worker.py")
        tar.add(VERIFY, arcname="verify_p3d.py")
        for file in sorted(COMPAT.rglob("*.py")):
            tar.add(file, arcname="compat/" + str(file.relative_to(COMPAT)))
    return protocol


def main() -> None:
    prepare()
    backend = RunPodBackend(Settings())
    pod = retry(backend.require_stopped_pod)
    started = time.time()
    owned = False
    client = None
    job_id = None
    try:
        owned = True
        backend.up(wait_setup=False)
        pod_id = backend.state["pod_id"]
        client = backend.client(ensure_setup=False)
        assert retry(client.health).get("gpu"), "GPU unavailable"
        assert not any(j.get("status") == "running" for j in retry(client.jobs)), "Another job owns the pod"
        preflight = retry(lambda: client.exec(
            f"test -f {REMOTE}/source/actionmesh/pipeline_with_3d.py && "
            f"test -d {REMOTE}/source/pretrained_weights/ActionMesh && "
            f"test ! -e {CASE}/run-record.json && "
            f"{REMOTE}/venv/bin/python -c "
            + shlex.quote("from actionmesh.pipeline_with_3d import ActionMeshPipelineWithMeshInput; print('mesh_input_ready')"),
            cwd=REMOTE + "/source", timeout=90,
        ))
        write("remote-preflight.json", {"rc": preflight["rc"], "stdout": preflight["stdout"][-1000:], "stderr": preflight["stderr"][-2000:]})
        if preflight["rc"]:
            raise RuntimeError("Remote mesh-input mode is unavailable; see remote-preflight.json")
        retry(lambda: client.exec("mkdir -p " + shlex.quote(CASE), timeout=20))
        retry(lambda: client.put(OUT / "input.tar.gz", CASE + "/input.tar.gz"))
        extracted = retry(lambda: client.exec("tar --no-same-owner --no-same-permissions -xzf " + shlex.quote(CASE + "/input.tar.gz") + " -C " + shlex.quote(CASE), timeout=120))
        assert extracted["rc"] == 0, extracted["stderr"][-2000:]
        reference = retry(lambda: client.exec(
            f"/workspace/venvs/rdmesh/bin/python {CASE}/verify_p3d.py", timeout=120,
        ))
        shim = retry(lambda: client.exec(
            f"{REMOTE}/venv/bin/python {CASE}/verify_p3d.py", timeout=120,
            env={"PYTHONPATH": CASE + "/compat:" + REMOTE + "/source"},
        ))
        if reference["rc"] or shim["rc"]:
            write("sampler-validation-failure.json", {
                "reference_rc": reference["rc"], "reference_stderr": reference["stderr"][-2000:],
                "shim_rc": shim["rc"], "shim_stderr": shim["stderr"][-2000:],
            })
            raise RuntimeError("Sampler compatibility validation failed; refusing inference")
        write("sampler-raw-output.json", {
            "reference_stdout": reference["stdout"][-120000:], "reference_stderr": reference["stderr"][-6000:],
            "shim_stdout": shim["stdout"][-120000:], "shim_stderr": shim["stderr"][-6000:],
        })
        # Torch and container startup may print diagnostics around the result.
        marker = "ANIMAGIC_SAMPLER_RESULT_JSON="
        def parse_result(value):
            lines = [line.split(marker, 1)[1] for line in value["stdout"].splitlines() if marker in line]
            if len(lines) != 1:
                raise RuntimeError("Expected exactly one marked sampler result; see sampler-raw-output.json")
            return json.loads(lines[0])
        reference_data, shim_data = parse_result(reference), parse_result(shim)
        comparisons = []
        for left, right in zip(reference_data["tests"], shim_data["tests"]):
            assert (left["n"], left["k"], left["b"], left["r"]) == (right["n"], right["k"], right["b"], right["r"])
            comparisons.append({"count": left["n"], "samples": left["k"],
                                "random_start": left["r"],
                                "reference_first_indices": left["first"],
                                "shim_first_indices": right["first"],
                                "reference_indices_sha256": left["sha"],
                                "shim_indices_sha256": right["sha"],
                                "exact_index_match": left["sha"] == right["sha"]})
        write("sampler-validation.json", {"reference_backend": reference_data["backend"],
                                           "reference_backend_source_sha256": reference_data["source_sha"],
                                           "reference_torch": reference_data["torch"],
                                           "shim_backend": shim_data["backend"],
                                           "shim_backend_source_sha256": shim_data["source_sha"],
                                           "shim_torch": shim_data["torch"], "tests": comparisons,
                                           "gather_tests_passed": all(x["g"] == 0 for x in reference_data["tests"] + shim_data["tests"])})
        if not all(c["exact_index_match"] for c in comparisons):
            raise RuntimeError("Pure-Torch FPS diverged from cached PyTorch3D on synthetic points; refusing inference")
        command = f"cd {REMOTE}/source && timeout 2400 {REMOTE}/venv/bin/python {CASE}/worker.py"
        write("remote-job.json", {"status": "submitting", "pod": pod_id, "remote_case": CASE, "command": command, "time": time.time()})
        job_id = client.job(command, env={
            "ANIMAGIC_BOAR_MESH_AB_CASE": CASE,
            "HF_TOKEN": backend.s.hf_token or "",
            "HF_HUB_OFFLINE": "1",
            "HF_HUB_DISABLE_XET": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "PYTHONPATH": CASE + "/compat:" + REMOTE + "/source",
        })
        write("remote-job.json", {"status": "submitted", "pod": pod_id, "job": job_id, "remote_case": CASE, "command": command, "time": time.time()})
        print("ActionMesh mesh-input job submitted", flush=True)
        deadline = time.time() + 2500
        last = None
        while time.time() < deadline:
            progress = retry(lambda: client.exec(
                f"if test -f {CASE}/run-record.json; then "
                f"{REMOTE}/venv/bin/python -c " + shlex.quote(
                    "import json; from pathlib import Path; r=json.loads(Path('" + CASE + "/run-record.json').read_text()); print(json.dumps({'status':r.get('status'),'error_type':r.get('error_type'),'error':r.get('error')}))"
                ) + "; else echo '{\"status\":\"starting\"}'; fi", timeout=30))
            assert progress["rc"] == 0, progress["stderr"][-1000:]
            data = json.loads(progress["stdout"].strip())
            write("progress.json", data)
            if data["status"] != last:
                print("Worker:", data["status"], flush=True)
                last = data["status"]
            if data["status"] == "completed_needs_review":
                break
            if data["status"] == "failed":
                raise RuntimeError(f"Remote inference failed: {data.get('error_type')}: {data.get('error')}")
            status = retry(lambda: client.job_status(job_id, tail=0))
            if status.get("rc") is not None and status["rc"] != 0:
                raise RuntimeError(f"Remote worker exited with code {status['rc']}")
            time.sleep(15)
        else:
            raise TimeoutError("ActionMesh mesh-input worker exceeded budget")
        retry(lambda: client.get(CASE + "/manifest.json", OUT / "manifest.json"))
        manifest = json.loads((OUT / "manifest.json").read_text())
        for rel, digest in manifest.items():
            assert not Path(rel).is_absolute() and ".." not in Path(rel).parts
            dest = OUT / rel
            if not dest.exists() or sha(dest) != digest:
                retry(lambda rel=rel, dest=dest: client.get(CASE + "/" + rel, dest))
            assert sha(dest) == digest
        write("output-recovery.json", {"status": "all_manifest_files_retrieved_and_hash_verified", "files": len(manifest), "elapsed_seconds": time.time() - started})
        print("Recovered and verified native video+mesh outputs", flush=True)
    finally:
        if client is not None and job_id is not None:
            try:
                (OUT / "remote.log").write_text(client.job_status(job_id, tail=150000).get("log_tail", ""))
            except Exception:
                pass
            for name in ("run-record.json", "failure-traceback.txt"):
                try:
                    client.get(CASE + "/" + name, OUT / name)
                except Exception:
                    pass
        if owned:
            current_id = backend.state.get("pod_id", pod["id"])
            for attempt in range(6):
                current = retry(backend.find_pod)
                if current and current.get("desiredStatus") == "EXITED":
                    break
                try:
                    backend.rp.stop_pod(current_id)
                except Exception:
                    pass
                time.sleep(5)
            current = retry(backend.find_pod)
            write("gpu-stop.json", {"pod": current_id, "status": current.get("desiredStatus") if current else "missing", "elapsed_seconds": time.time() - started})
            assert current and current.get("desiredStatus") == "EXITED", "GPU stop did not verify"
            print("GPU stopped", flush=True)


if __name__ == "__main__":
    main()
