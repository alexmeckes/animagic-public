"""RunPod backend: one GPU pod with a persistent /workspace volume, driven through the agent in
animagic/remote/runpod_agent.py over RunPod's HTTP proxy.

Lifecycle (CLI: `animagic runpod up|status|stop|terminate|logs`):
  create pod (docker command decodes the agent from an env var and starts it, then hands over to the
  image's /start.sh so SSH keeps working) -> wait for /health -> upload setup.sh + matte.py -> run setup
  as a background job (idempotent, ~40-60 min the first time, seconds afterwards) -> ready.
Stages upload inputs, start a job in the right venv, poll, and download the result.
"""
from __future__ import annotations

import base64
import gzip
import json
import secrets
import shlex
import time
import uuid
from pathlib import Path

import httpx

from ..config import Settings
from ..stages.recon import ReconOutput

REMOTE = Path(__file__).parent.parent / "remote"
STATE_FILE = Path(".runpod_state.json")
WORK = "/workspace"
AROOT = f"{WORK}/animagic"


class AgentError(RuntimeError):
    pass


class AgentClient:
    def __init__(self, base_url: str, token: str):
        self.base_url = base_url
        self.c = httpx.Client(base_url=base_url, headers={"X-Animagic-Token": token}, timeout=120)

    def health(self) -> dict:
        r = self.c.get("/health", timeout=30)
        r.raise_for_status()
        return r.json()

    CHUNK = 6 * 1024 * 1024  # RunPod's proxy drops requests longer than ~100 s; keep each part small

    def _put_bytes(self, remote: str, data: bytes) -> dict:
        # /health can become ready before the proxy consistently routes file
        # requests. Replaying this PUT writes the same bytes to the same path;
        # never apply this retry policy to job submission.
        for attempt in range(3):
            try:
                r = self.c.put("/files", params={"path": remote}, content=data, timeout=300)
                r.raise_for_status()
                return r.json()
            except (httpx.HTTPError, OSError):
                if attempt == 2:
                    raise
                time.sleep(3)

    def put(self, local: Path, remote: str) -> dict:
        size = local.stat().st_size
        if size <= self.CHUNK:
            with open(local, "rb") as fh:
                return self._put_bytes(remote, fh.read())
        parts = []
        with open(local, "rb") as fh:
            i = 0
            while True:
                data = fh.read(self.CHUNK)
                if not data:
                    break
                part = f"{remote}.part{i:04d}"
                self._put_bytes(part, data)
                parts.append(part)
                i += 1
        q = " ".join(shlex.quote(p) for p in parts)
        r = self.exec(f"cat {q} > {shlex.quote(remote)} && rm -f {q} && stat -c %s {shlex.quote(remote)}", timeout=120)
        if r["rc"] != 0 or int(r["stdout"].strip() or 0) != size:
            raise AgentError(f"chunked upload of {local.name} failed: {r}")
        return {"ok": True, "path": remote, "bytes": size, "parts": len(parts)}

    def get(self, remote: str, local: Path) -> Path:
        local.parent.mkdir(parents=True, exist_ok=True)
        with self.c.stream("GET", "/files", params={"path": remote}, timeout=1800) as r:
            if r.status_code == 404:
                raise AgentError(f"remote file missing: {remote}")
            r.raise_for_status()
            with open(local, "wb") as fh:
                for chunk in r.iter_bytes(1 << 20):
                    fh.write(chunk)
        return local

    def exec(self, cmd: str, cwd: str | None = None, timeout: float = 60, env: dict | None = None) -> dict:
        r = self.c.post("/exec", json={"cmd": cmd, "cwd": cwd, "timeout": timeout, "env": env or {}}, timeout=timeout + 15)
        r.raise_for_status()
        return r.json()

    def exists(self, path: str) -> bool:
        return self.exec(f"test -e {shlex.quote(path)}")["rc"] == 0

    def job(self, cmd: str, cwd: str | None = None, env: dict | None = None) -> str:
        r = self.c.post("/jobs", json={"cmd": cmd, "cwd": cwd, "env": env or {}})
        r.raise_for_status()
        return r.json()["id"]

    def jobs(self) -> list[dict]:
        r = self.c.get("/jobs", timeout=30)
        r.raise_for_status()
        return r.json()

    def job_status(self, jid: str, tail: int = 4000) -> dict:
        r = self.c.get(f"/jobs/{jid}", params={"tail": tail})
        if r.status_code == 404:
            # the agent answers 404 with JSON; anything else is the proxy, which wait_job retries
            try:
                if r.json().get("error") == "no such job":
                    return {"status": "unknown", "log_tail": ""}
            except ValueError:
                pass
            r.raise_for_status()
        r.raise_for_status()
        return r.json()

    def wait_job(self, jid: str, timeout: float, poll: float = 10, log=None, label: str = "job") -> dict:
        t0 = time.time()
        last_line = ""
        failures = 0
        while True:
            try:
                st = self.job_status(jid)
                failures = 0
            except (httpx.HTTPError, OSError) as exc:
                failures += 1
                if failures > 30:
                    raise AgentError(f"lost contact with the agent while waiting for {label}: {exc}") from exc
                if log:
                    log(f"{label}: agent unreachable ({type(exc).__name__}), retrying")
                time.sleep(poll)
                continue
            tail = st.get("log_tail", "").strip().splitlines()
            if log and tail and tail[-1] != last_line:
                last_line = tail[-1]
                log(f"{label}: {last_line[:160]}")
            if st["status"] == "done":
                return st
            if st["status"] in ("failed", "unknown"):
                raise AgentError(f"{label} {st['status']} (rc={st.get('rc')}):\n" + "\n".join(tail[-40:]))
            if time.time() - t0 > timeout:
                raise AgentError(f"{label} timed out after {timeout:.0f}s:\n" + "\n".join(tail[-20:]))
            time.sleep(poll)


def _load_state() -> dict:
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}


def _save_state(state: dict) -> None:
    tmp = STATE_FILE.with_suffix('.tmp')
    tmp.touch(mode=0o600, exist_ok=True)
    tmp.chmod(0o600)
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(STATE_FILE)


def _capacity_error(exc: Exception) -> bool:
    from runpod.error import QueryError
    return isinstance(exc, QueryError) and any(message in str(exc).lower() for message in (
        'not enough free gpus', 'no instances currently available', 'no instances available',
    ))


class RunPodBackend:
    name = "runpod"

    def __init__(self, settings: Settings):
        import logging

        import runpod
        logging.getLogger("httpx").setLevel(logging.WARNING)
        if not settings.runpod_api_key:
            raise RuntimeError("RUNPOD_API_KEY is not set (put it in .env)")
        runpod.api_key = settings.runpod_api_key
        self.rp = runpod
        self.s = settings
        self.state = _load_state()
        self._client: AgentClient | None = None

    # ------------------------------------------------------------------ pod lifecycle
    def find_pod(self) -> dict | None:
        pods = self.rp.get_pods() or []
        pid = self.state.get("pod_id")
        for p in pods:
            if pid and p.get("id") == pid:
                return p
        if pid:
            return None  # Never silently adopt an older same-name recovery pod.
        for p in pods:
            if p.get("name") == self.s.runpod_pod_name:
                return p
        return None

    def require_stopped_pod(self) -> dict:
        pod = self.find_pod()
        if not pod or pod.get('id') != self.state.get('pod_id') or pod.get('desiredStatus') != 'EXITED':
            raise RuntimeError('Expected the recorded dedicated pod to be stopped')
        volume = self.s.runpod_network_volume_id
        if volume and self.pod_network_volume(pod) != volume:
            raise RuntimeError('Recorded pod does not use the configured network volume')
        return pod

    def pod_network_volume(self, pod: dict) -> str | None:
        # The installed SDK's GraphQL selection omits networkVolumeId. Missing
        # metadata is not evidence that a pod has no network volume.
        if 'networkVolumeId' in pod:
            return pod['networkVolumeId']
        response = httpx.get(
            f"https://rest.runpod.io/v1/pods/{pod['id']}",
            headers={'Authorization': f'Bearer {self.s.runpod_api_key}'}, timeout=30,
        )
        response.raise_for_status()
        data = response.json()
        if data.get('id') != pod['id'] or 'networkVolumeId' not in data:
            raise RuntimeError('Could not verify pod network volume from RunPod')
        return data['networkVolumeId']

    def require_running_portable_pod(self) -> dict:
        """Validate a pod whose lifecycle is owned by an enclosing session."""
        pod = self.find_pod()
        if (not pod or pod.get('id') != self.state.get('pod_id')
                or pod.get('desiredStatus') != 'RUNNING' or not pod.get('gpuCount')):
            raise RuntimeError('Expected the recorded GPU pod to be running')
        volume = self.s.runpod_network_volume_id
        if not volume or self.pod_network_volume(pod) != volume:
            raise RuntimeError('Borrowed GPU requires its verified portable network volume')
        if self.state.get('pending_create'):
            raise RuntimeError('Reconcile pending_create before borrowing a GPU')
        return pod

    def proxy_url(self, pod_id: str) -> str:
        return f"https://{pod_id}-{self.s.runpod_agent_port}.proxy.runpod.net"

    def _agent_env(self, token: str) -> dict:
        agent_src = (REMOTE / "runpod_agent.py").read_bytes()
        b64 = base64.b64encode(gzip.compress(agent_src, 9)).decode()
        env = {"ANIMAGIC_TOKEN": token, "ANIMAGIC_AGENT_PORT": str(self.s.runpod_agent_port),
               "ANIMAGIC_ROOT": AROOT, "ANIMAGIC_AGENT_B64": b64}
        if self.s.hf_token:
            env["HF_TOKEN"] = self.s.hf_token
        return env

    @staticmethod
    def _docker_cmd() -> str:
        """Container start command: decode + launch the agent, then hand over to the image's /start.sh (SSH).

        RunPod interpolates this string into a GraphQL mutation unescaped, so it must not contain double quotes.
        """
        inner = (f"mkdir -p {AROOT} && echo $ANIMAGIC_AGENT_B64 | base64 -d | gunzip > {AROOT}/agent.py && "
                 f"(nohup python3 {AROOT}/agent.py >> {AROOT}/agent.log 2>&1 &) ; "
                 "if [ -x /start.sh ]; then exec /start.sh; else sleep infinity; fi")
        assert '"' not in inner
        return f"bash -c '{inner}'"

    def create(self, log=print) -> dict:
        if self.state.get('pending_create'):
            raise RuntimeError('A pod creation outcome is unresolved; reconcile pending_create before retrying')
        token = secrets.token_urlsafe(24)
        last_err: Exception | None = None
        for gpu in [g.strip() for g in self.s.runpod_gpu_types.split(",") if g.strip()]:
            log(f"creating pod '{self.s.runpod_pod_name}' on {gpu} ({self.s.runpod_cloud}) ...")
            previous = dict(self.state)
            self.state['pending_create'] = dict(name=self.s.runpod_pod_name, gpu=gpu, token=token,
                                                network_volume_id=self.s.runpod_network_volume_id, time=time.time())
            _save_state(self.state)
            try:
                pod = self.rp.create_pod(
                    name=self.s.runpod_pod_name, image_name=self.s.runpod_image, gpu_type_id=gpu,
                    cloud_type=self.s.runpod_cloud, gpu_count=1, support_public_ip=True, start_ssh=True,
                    volume_in_gb=0 if self.s.runpod_network_volume_id else self.s.runpod_volume_gb,
                    container_disk_in_gb=self.s.runpod_container_disk_gb,
                    volume_mount_path=WORK, ports=f"{self.s.runpod_agent_port}/http,22/tcp",
                    env=self._agent_env(token), docker_args=self._docker_cmd(),
                    network_volume_id=self.s.runpod_network_volume_id or None,
                )
            except Exception as exc:  # noqa: BLE001
                if not _capacity_error(exc):
                    raise RuntimeError('Pod creation failed or has an uncertain outcome; reconcile pending_create before retrying') from exc
                self.state = previous
                _save_state(self.state)
                last_err = exc
                log(f"  {gpu}: {exc}")
                continue
            self.state = {"pod_id": pod["id"], "token": token, "name": self.s.runpod_pod_name, "gpu": gpu,
                          "created": time.time(), "network_volume_id": self.s.runpod_network_volume_id,
                          "retained_pod_ids": previous.get('retained_pod_ids', [])}
            _save_state(self.state)
            log(f"  pod {pod['id']} created")
            return pod
        raise RuntimeError(f"could not create a pod on any of {self.s.runpod_gpu_types}: {last_err}")

    def replace_unavailable_pod(self, pod: dict, log=print) -> dict:
        current = self.require_stopped_pod()
        volume = self.s.runpod_network_volume_id
        if not self.s.runpod_replace_unavailable or not volume or current['id'] != pod['id']:
            raise RuntimeError('Capacity replacement requires opt-in and a matching portable network volume')
        log('Creating a replacement on the same network volume; retaining the stopped pod')
        replacement = self.create(log)
        self.state['retained_pod_ids'] = list(dict.fromkeys([*self.state.get('retained_pod_ids', []), current['id']]))
        self._client = None
        _save_state(self.state)
        return replacement

    def up(self, log=print, wait_setup: bool = True) -> dict:
        if self.state.get('pending_create'):
            raise RuntimeError('Reconcile pending_create before starting or replacing a pod')
        pod = self.find_pod()
        if pod is None:
            pod = self.create(log)
        else:
            if self.s.runpod_network_volume_id and self.pod_network_volume(pod) != self.s.runpod_network_volume_id:
                raise RuntimeError('Pod and configured network volume differ; migration/adoption must be verified first')
            status = pod.get("desiredStatus")
            if status == "EXITED":
                log(f"resuming stopped pod {pod['id']} ...")
                try:
                    self.rp.resume_pod(pod["id"], gpu_count=1)
                except Exception as exc:
                    if not (_capacity_error(exc) and self.s.runpod_replace_unavailable):
                        raise
                    pod = self.replace_unavailable_pod(pod, log)
                time.sleep(5)
                resumed = self.rp.get_pod(pod["id"]) or {}
                if resumed.get("desiredStatus") == "RUNNING" and resumed.get("gpuCount", 1) == 0:
                    raise RuntimeError('Pod has zero GPUs; preserve its disk and recover/migrate it before inference')
            elif status != "RUNNING":
                log(f"pod {pod['id']} is {status}; waiting")
            if not self.state.get("token"):
                raise RuntimeError(f"pod {pod['id']} exists but {STATE_FILE} has no token; recover its agent credentials before proceeding")
            self.state["pod_id"] = pod["id"]
            _save_state(self.state)
        if self.s.runpod_network_volume_id and self.pod_network_volume(pod) != self.s.runpod_network_volume_id:
            raise RuntimeError('Created or resumed pod does not use the configured network volume; refusing setup')
        client = self.wait_agent(log)
        if not client.health().get('gpu'):
            raise RuntimeError('Agent is reachable but no GPU is available; refusing inference setup')
        if wait_setup:
            self.ensure_setup(log)
        return self.status()

    def wait_agent(self, log=print, timeout: float = 1200) -> AgentClient:
        url = self.proxy_url(self.state["pod_id"])
        client = AgentClient(url, self.state["token"])
        t0 = time.time()
        last = None
        while time.time() - t0 < timeout:
            try:
                h = client.health()
                log(f"agent up at {url} | gpu: {h.get('gpu')}")
                self._client = client
                return client
            except Exception as exc:  # noqa: BLE001
                msg = type(exc).__name__
                if msg != last:
                    log(f"waiting for agent ({msg}) ...")
                    last = msg
                time.sleep(10)
        raise RuntimeError(f"agent did not come up within {timeout:.0f}s at {url}")

    def client(self, log=print, ensure_setup: bool = True, marker: str = ".setup_done") -> AgentClient:
        """Agent client for a running pod. With ensure_setup, block until ``marker`` exists (the stage's
        prerequisite: .skintokens_done for rig, .setup_done for recon)."""
        if self._client is not None:
            if ensure_setup:
                health = self._client.health()
                if not health.get('gpu'):
                    raise RuntimeError('No GPU is available; refusing inference setup on a recovery pod')
                if not health['markers'].get(marker):
                    self.ensure_setup(log)
            return self._client
        if not self.state.get("pod_id"):
            if not self.s.runpod_auto_start:
                raise RuntimeError("no RunPod pod recorded; run `animagic runpod up` (or set ANIMAGIC_RUNPOD_AUTO_START=true)")
            self.up(log)
            return self._client
        pod = self.find_pod()
        if pod is None or pod.get("desiredStatus") != "RUNNING":
            if not self.s.runpod_auto_start:
                raise RuntimeError("RunPod pod is not running; run `animagic runpod up` (or set ANIMAGIC_RUNPOD_AUTO_START=true)")
            self.up(log)
            return self._client
        client = self.wait_agent(log, timeout=300)
        if ensure_setup:
            health = client.health()
            if not health.get('gpu'):
                raise RuntimeError('No GPU is available; refusing inference setup on a recovery pod')
            if not health['markers'].get(marker):
                self.ensure_setup(log)
        return client

    def ensure_setup(self, log=print, timeout: float = 4 * 3600) -> None:
        c = self._client or self.wait_agent(log)
        for name in ("runpod_setup.sh", "runpod_matte.py"):
            c.put(REMOTE / name, f"{AROOT}/{name}")
        if c.health()["markers"].get(".setup_done"):
            log("setup already complete")
            return
        jid = self.state.get("setup_job")
        if jid and c.job_status(jid)["status"] == "running":
            log(f"attaching to running setup job {jid}")
        else:
            jid = c.job(f"bash {AROOT}/runpod_setup.sh", cwd=AROOT, env={"HF_TOKEN": self.s.hf_token or ""})
            self.state["setup_job"] = jid
            _save_state(self.state)
            log(f"setup started (job {jid}); first run takes ~40-60 min (pytorch3d compile + 36 GB of weights)")
        c.wait_job(jid, timeout=timeout, poll=20, log=log, label="setup")
        log("setup complete")

    def status(self) -> dict:
        pod = self.find_pod()
        out: dict = {"pod": None, "agent": None, "state_file": str(STATE_FILE)}
        if pod:
            rt = pod.get("runtime") or {}
            ssh = None
            for p in rt.get("ports") or []:
                if p.get("privatePort") == 22 and p.get("type") == "tcp":
                    ssh = f"ssh root@{p.get('ip')} -p {p.get('publicPort')}"
            out["pod"] = {"id": pod["id"], "name": pod.get("name"), "status": pod.get("desiredStatus"),
                          "gpu": (pod.get("machine") or {}).get("gpuDisplayName"), "cost_per_hr": pod.get("costPerHr"),
                          "uptime_s": rt.get("uptimeInSeconds"), "ssh": ssh,
                          "agent_url": self.proxy_url(pod["id"])}
            if pod.get("desiredStatus") == "RUNNING" and self.state.get("token"):
                try:
                    out["agent"] = AgentClient(self.proxy_url(pod["id"]), self.state["token"]).health()
                except Exception as exc:  # noqa: BLE001
                    out["agent"] = {"error": f"{type(exc).__name__}: {exc}"}
        return out

    def stop(self) -> None:
        pod = self.find_pod()
        if pod:
            self.rp.stop_pod(pod["id"])

    def terminate(self) -> None:
        pod = self.find_pod()
        if pod:
            self.rp.terminate_pod(pod["id"])
        if STATE_FILE.exists():
            STATE_FILE.unlink()
        self.state = {}

    def job_log(self, jid: str, tail: int = 20000) -> str:
        return self.client(ensure_setup=False).job_status(jid, tail=tail).get("log_tail", "")

    # ------------------------------------------------------------------ stages
    def bpy_start_command(self, c: AgentClient, receipt: str, *, legacy_attempts: int = 120) -> str:
        """Shared service setup for regular rigs and conditioned experiments."""
        if self.s.runpod_lazy_bpy_start:
            c.put(REMOTE / "skintokens_bpy_start.py", f"{AROOT}/skintokens_bpy_start.py")
            return f"python3 {AROOT}/skintokens_bpy_start.py --receipt {shlex.quote(receipt)}"
        py = f"{WORK}/venvs/skintokens/bin/python"
        return ("if ! curl -sf localhost:59876/ping >/dev/null; then "
                f"(nohup {py} bpy_server.py >> {AROOT}/bpy_server.log 2>&1 &); "
                f"for i in $(seq 1 {int(legacy_attempts)}); do curl -sf localhost:59876/ping >/dev/null && break; sleep 5; done; fi && "
                "curl -sf localhost:59876/ping >/dev/null")

    def rig(self, mesh: Path, out_dir: Path, *, use_skeleton: bool = False, log_dir: Path | None = None) -> Path:
        c = self.client(marker=".skintokens_done")
        d = f"{AROOT}/data/rig_{uuid.uuid4().hex[:8]}"
        ext = mesh.suffix.lower() or ".glb"
        c.put(mesh, f"{d}/in{ext}")
        py = f"{WORK}/venvs/skintokens/bin/python"
        # demo.py spawns bpy_server.py and gives it ~30 s to answer; a cold import from the network volume takes
        # longer than that, so keep one bpy_server running per pod boot and only run demo.py once it answers.
        startup = self.bpy_start_command(c, f"{d}/startup.json")
        cmd = (f"cd {WORK}/SkinTokens && export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 && "
               + startup + " && " +
               f"{py} demo.py --input {d}/in{ext} --output {d}/out.glb --use_transfer" + (" --use_skeleton" if use_skeleton else ""))
        t0 = time.time()
        jid = c.job(cmd, env={"HF_TOKEN": self.s.hf_token or ""})
        try:
            st = c.wait_job(jid, timeout=1800, label="rig")
        finally:
            # Startup diagnostics must survive a later inference/export failure.
            if log_dir:
                log_dir.mkdir(parents=True, exist_ok=True)
                (log_dir / "runpod_rig.log").write_text(c.job_status(jid, tail=200000).get("log_tail", ""))
                if self.s.runpod_lazy_bpy_start and c.exists(f"{d}/startup.json"):
                    c.get(f"{d}/startup.json", log_dir / "runpod_startup.json")
        out_dir.mkdir(parents=True, exist_ok=True)
        out = c.get(f"{d}/out.glb", out_dir / "rigged.glb")
        c.exec(f"rm -rf {shlex.quote(d)}")
        print(f"[animagic] rig on runpod took {time.time() - t0:.0f}s (rc={st.get('rc')})")
        return out

    def track(self, video: Path, queries: Path, out_dir: Path, *, max_width: int = 1280, log_dir: Path | None = None,
              **context) -> Path:
        """CoTracker3 on the pod: full-resolution clip + (N,2) query pixels at frame 0 -> tracks.npz."""
        c = self.client(marker=".cotracker_done")
        c.put(REMOTE / "runpod_track.py", f"{AROOT}/runpod_track.py")  # keep the pod's copy current
        name = f"t{uuid.uuid4().hex[:8]}"
        d = f"{AROOT}/data/{name}"
        c.put(video, f"{d}/clip.mp4")
        c.put(queries, f"{d}/{'queries.npz' if queries.suffix == '.npz' else 'queries.npy'}")
        py = f"{WORK}/venvs/rdmesh/bin/python"
        qname = "queries.npz" if queries.suffix == ".npz" else "queries.npy"
        backward = " --backward" if context.get("backward") else ""
        crop = ""
        if context.get("crop"):
            c.put(Path(context["crop"]), f"{d}/crop.npz")
            crop = " --crop crop.npz"
        cmd = (f"cd {d} && export TORCH_HOME={WORK}/weights/torch OMP_NUM_THREADS=8 && "
               f"{py} {AROOT}/runpod_track.py --video clip.mp4 --queries {qname} --out tracks.npz --max-width {max_width}{backward}{crop}")
        t0 = time.time()
        jid = c.job(cmd)
        c.wait_job(jid, timeout=1800, poll=5, label="track")
        out_dir.mkdir(parents=True, exist_ok=True)
        out = c.get(f"{d}/tracks.npz", out_dir / "tracks.npz")
        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / "runpod_track.log").write_text(c.job_status(jid, tail=100000).get("log_tail", ""))
        c.exec(f"rm -rf {shlex.quote(d)}")
        print(f"[animagic] track on runpod took {time.time() - t0:.0f}s")
        return out

    def reshoot(self, video81: Path, prompt: str, cam_type: int, out_dir: Path, *, custom_cams: dict | None = None,
                cfg_scale: float = 5.0, log_dir: Path | None = None) -> Path:
        """ReCamMaster on the pod: 81-frame clip -> the same clip re-rendered along camera trajectory `cam_type`.
        custom_cams: {"cam11": {"frame0": "<matrix>", ...}, ...} merged into the repo's camera_extrinsics.json."""
        c = self.client(marker=".recammaster_done")
        repo = f"{WORK}/ReCamMaster"
        name = f"r{uuid.uuid4().hex[:8]}"
        d = f"{AROOT}/data/{name}"
        c.put(video81, f"{d}/videos/clip.mp4")
        meta = Path("/tmp") / f"{name}_metadata.csv"
        meta.write_text("file_name,text\nclip.mp4,\"" + prompt.replace('"', "'") + "\"\n")
        c.put(meta, f"{d}/metadata.csv")
        if custom_cams:
            cj = Path("/tmp") / f"{name}_cams.json"
            cj.write_text(json.dumps(custom_cams))
            c.put(cj, f"{d}/custom_cams.json")
            merge = (f"{WORK}/venvs/recam/bin/python - <<'EOF'\nimport json\np='{repo}/example_test_data/cameras/camera_extrinsics.json'\n"
                     f"d=json.load(open(p)); c=json.load(open('{d}/custom_cams.json'))\n"
                     "for cam, frames in c.items():\n    for f, m in frames.items():\n        d[f][cam]=m\n"
                     "json.dump(d, open(p,'w'))\nprint('merged', list(c))\nEOF\n")
        else:
            merge = ""
        py = f"{WORK}/venvs/recam/bin/python"
        cmd = (f"cd {repo} && export PYTHONPATH={repo} OMP_NUM_THREADS=8 && {merge}"
               f"{py} inference_recammaster.py --cam_type {cam_type} --dataset_path {d} --output_dir {d}/results --cfg_scale {cfg_scale}")
        t0 = time.time()
        jid = c.job(cmd)
        c.wait_job(jid, timeout=3600, poll=10, label="reshoot")
        ls = c.exec(f"ls -1 {d}/results/cam_type{cam_type}/*.mp4")
        cands = [ln.strip() for ln in ls["stdout"].splitlines() if ln.strip()]
        if not cands:
            raise AgentError("ReCamMaster produced no video:\n" + c.job_status(jid, tail=6000).get("log_tail", ""))
        out_dir.mkdir(parents=True, exist_ok=True)
        out = c.get(cands[0], out_dir / f"reshoot_cam{cam_type}.mp4")
        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / f"runpod_reshoot_cam{cam_type}.log").write_text(c.job_status(jid, tail=100000).get("log_tail", ""))
        print(f"[animagic] reshoot cam{cam_type} on runpod took {time.time() - t0:.0f}s")
        return out

    def sync_package(self) -> None:
        """Upload the animagic package so pod-side scripts can import the solver."""
        import io
        import tarfile
        c = self.client(ensure_setup=False)
        buf = io.BytesIO()
        pkg = Path(__file__).parents[1]
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for f in pkg.rglob("*.py"):
                tar.add(f, arcname=str(Path("animagic") / f.relative_to(pkg)))
        tmp = Path("/tmp/animagic_pkg.tgz")
        tmp.write_bytes(buf.getvalue())
        c.put(tmp, f"{WORK}/animagic_pkg/animagic_pkg.tgz")
        c.exec(f"cd {WORK}/animagic_pkg && rm -rf animagic && tar xzf animagic_pkg.tgz", timeout=60)

    def solve(self, bundle: Path, out_dir: Path, *, w_sil: float | None = None, iters: int | None = None,
              log_dir: Path | None = None, tag: str = "solve", extra_args: str = "") -> Path:
        """Run the skeleton solve (tracks + prior + silhouette) on the pod's GPU."""
        c = self.client(ensure_setup=False)
        c.put(REMOTE / "runpod_solve.py", f"{AROOT}/runpod_solve.py")
        name = f"s{uuid.uuid4().hex[:8]}"
        d = f"{AROOT}/data/{name}"
        c.put(bundle, f"{d}/bundle.npz")
        py = f"{WORK}/venvs/rdmesh/bin/python"
        extra = (f" --w-sil {w_sil}" if w_sil is not None else "") + (f" --iters {iters}" if iters is not None else "") + (f" {extra_args}" if extra_args else "")
        cmd = (f"cd {d} && export PYTHONPATH={WORK}/animagic_pkg OMP_NUM_THREADS=8 && "
               f"{py} {AROOT}/runpod_solve.py --bundle bundle.npz --out result.npz{extra}")
        t0 = time.time()
        jid = c.job(cmd)
        c.wait_job(jid, timeout=3600, poll=5, label=tag)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = c.get(f"{d}/result.npz", out_dir / f"{tag}.npz")
        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / f"runpod_{tag}.log").write_text(c.job_status(jid, tail=100000).get("log_tail", ""))
        c.exec(f"rm -rf {shlex.quote(d)}")
        print(f"[animagic] {tag} on runpod took {time.time() - t0:.0f}s")
        return out

    def recon(self, video: Path, mesh: Path, out_dir: Path, *, seed: int, n_frames: int, duration: float,
              concept: str = "", rig_data: Path | None = None, log_dir: Path | None = None, opts: dict | None = None) -> ReconOutput:
        opts = opts or {}
        c = self.client()
        c.put(REMOTE / "runpod_matte.py", f"{AROOT}/runpod_matte.py")  # keep the pod's copy current
        name = f"a{uuid.uuid4().hex[:8]}"
        repo = f"{WORK}/R-DMesh"
        c.put(mesh, f"{repo}/test_data/meshes/{name}.glb")
        c.put(video, f"{AROOT}/data/{name}_raw.mp4")
        py = f"{WORK}/venvs/rdmesh/bin/python"
        # cap CPU threads: onnxruntime/rembg otherwise spawn one thread per host core and starve the agent
        # --no_jump: our clips start at the rest pose, so R-DMesh's first-frame rectification only adds drift
        # (fox ground truth: 13.6% -> 5.4% vertex error with it off)
        extra = opts.get("extra_args", "--no_jump")
        matte_cmd = (f"{py} {AROOT}/runpod_matte.py {AROOT}/data/{name}_raw.mp4 test_data/videos/{name}.mp4"
                     if opts.get("matte", True) else f"cp {AROOT}/data/{name}_raw.mp4 test_data/videos/{name}.mp4")
        cmd = (f"cd {repo} && export PYTHONPATH={repo} U2NET_HOME={WORK}/weights/rembg OMP_NUM_THREADS=8 "
               f"MKL_NUM_THREADS=8 && {matte_cmd} && "
               f"{py} test_drive.py --mesh_list {name}.glb --video_list {name}.mp4 --rf_exp rdmeshdit --rf_epoch f "
               f"--num_hops {opts.get('num_hops', 5)} --alpha_hops {opts.get('alpha_hops', 0.7)} "
               f"--num_traj {opts.get('num_traj', 4096)} --guidance_scale {opts.get('guidance_scale', 1.5)} "
               f"--export --just_export --seed {seed} {extra}")
        t0 = time.time()
        jid = c.job(cmd, env={"HF_TOKEN": self.s.hf_token or ""})
        c.wait_job(jid, timeout=3600, label="recon")
        ls = c.exec(f"ls -1 {repo}/output_videos/rdmeshdit/f/rdmesh/{name}_*.glb")
        cands = [ln.strip() for ln in ls["stdout"].splitlines() if ln.strip()]
        if not cands:
            raise AgentError("R-DMesh produced no GLB:\n" + c.job_status(jid, tail=6000).get("log_tail", ""))
        out_dir.mkdir(parents=True, exist_ok=True)
        out = c.get(cands[0], out_dir / "rdmesh.glb")
        if log_dir:
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / "runpod_recon.log").write_text(c.job_status(jid, tail=200000).get("log_tail", ""))
        c.exec(f"rm -f {AROOT}/data/{name}_raw.mp4")
        return ReconOutput(kind="glb_morphs", path=out, meta={"remote_seconds": round(time.time() - t0, 1),
                                                                "output_name": Path(cands[0]).name})
