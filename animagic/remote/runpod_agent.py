#!/usr/bin/env python3
"""animagic pod agent: a tiny token-protected HTTP API to move files and run jobs on a RunPod pod.

Standard library only, so it starts instantly on any RunPod image. Launched by the pod's docker
command (see runpod_backend.py); listens on ANIMAGIC_AGENT_PORT (default 8000), which RunPod exposes
at https://<pod-id>-8000.proxy.runpod.net. Every request must carry the X-Animagic-Token header.

  GET  /health                      -> gpu, disk, setup markers
  PUT  /files?path=...              -> write request body to path
  GET  /files?path=...              -> stream file
  GET  /ls?path=...                 -> directory listing
  POST /exec   {cmd, cwd, timeout}  -> run synchronously (short commands)
  POST /jobs   {cmd, cwd, env}      -> start background job -> {id}
  GET  /jobs/<id>?tail=N            -> status + log tail
  POST /jobs/<id>/kill
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(os.environ.get("ANIMAGIC_ROOT", "/workspace/animagic"))
TOKEN = os.environ.get("ANIMAGIC_TOKEN", "")
PORT = int(os.environ.get("ANIMAGIC_AGENT_PORT", "8000"))
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def nvidia_smi() -> str | None:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def start_job(cmd: str, cwd: str | None, env: dict | None) -> dict:
    jid = uuid.uuid4().hex[:12]
    (ROOT / "jobs").mkdir(parents=True, exist_ok=True)
    log = ROOT / "jobs" / f"{jid}.log"
    f = open(log, "wb")
    proc = subprocess.Popen(["bash", "-lc", cmd], cwd=cwd or str(ROOT), stdout=f, stderr=subprocess.STDOUT,
                            env={**os.environ, **(env or {})}, start_new_session=True)
    job = {"id": jid, "cmd": cmd, "cwd": cwd, "pid": proc.pid, "status": "running", "rc": None,
           "started": time.time(), "finished": None, "log": str(log)}
    with LOCK:
        JOBS[jid] = job

    def waiter():
        rc = proc.wait()
        log_error = None
        try:
            f.close()
        except OSError as exc:
            log_error = str(exc)
        finally:
            with LOCK:
                job.update(status="done" if rc == 0 else "failed", rc=rc, finished=time.time())
                if log_error is not None:
                    job["log_error"] = log_error

    threading.Thread(target=waiter, daemon=True).start()
    return job


def tail_file(path: str, n: int) -> str:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - n))
            return fh.read().decode("utf-8", "replace")
    except OSError:
        return ""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # keep the agent log quiet
        pass

    # ---- helpers
    def _auth(self) -> bool:
        return bool(TOKEN) and self.headers.get("X-Animagic-Token") == TOKEN

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode())

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    # ---- routes
    def do_GET(self):
        if not self._auth():
            return self._json(401, {"error": "unauthorized"})
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/health":
            markers = {m: (ROOT / m).exists() for m in (".apt_done", ".skintokens_done", ".rdmesh_done", ".setup_done")}
            markers.update({p.name: True for p in ROOT.glob(".*_done")})
            markers["weights_complete"] = Path("/workspace/weights/rdmesh/.complete").exists()
            du = shutil.disk_usage(ROOT if ROOT.exists() else "/")
            return self._json(200, {"ok": True, "root": str(ROOT), "gpu": nvidia_smi(), "disk_free_gb": round(du.free / 1e9, 1),
                                    "markers": markers, "jobs": {j: JOBS[j]["status"] for j in JOBS}, "time": time.time()})
        if u.path == "/jobs":
            return self._json(200, list(JOBS.values()))
        if u.path.startswith("/jobs/"):
            job = JOBS.get(u.path.split("/")[2])
            if not job:
                return self._json(404, {"error": "no such job"})
            n = int(q.get("tail", ["4000"])[0])
            return self._json(200, {**job, "log_tail": tail_file(job["log"], n)})
        if u.path == "/files":
            p = resolve(q["path"][0])
            if not p.is_file():
                return self._json(404, {"error": f"no such file {p}"})
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(p.stat().st_size))
            self.end_headers()
            with open(p, "rb") as fh:
                shutil.copyfileobj(fh, self.wfile, 1 << 20)
            return None
        if u.path == "/ls":
            p = resolve(q.get("path", [str(ROOT)])[0])
            if not p.is_dir():
                return self._json(404, {"error": f"no such dir {p}"})
            return self._json(200, [{"name": c.name, "dir": c.is_dir(), "size": c.stat().st_size if c.is_file() else None}
                                    for c in sorted(p.iterdir())])
        return self._json(404, {"error": "unknown route"})

    def do_PUT(self):
        if not self._auth():
            return self._json(401, {"error": "unauthorized"})
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path != "/files":
            return self._json(404, {"error": "unknown route"})
        p = resolve(q["path"][0])
        n = int(self.headers.get("Content-Length") or 0)
        remaining = n
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "wb") as fh:
                while remaining > 0:
                    chunk = self.rfile.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    fh.write(chunk)
                    remaining -= len(chunk)
        except OSError as exc:  # e.g. volume full: answer instead of dropping the connection
            return self._json(507, {"error": f"{type(exc).__name__}: {exc}", "path": str(p)})
        return self._json(200, {"ok": True, "path": str(p), "bytes": n - remaining})

    def do_POST(self):
        if not self._auth():
            return self._json(401, {"error": "unauthorized"})
        u = urlparse(self.path)
        body = json.loads(self._body() or b"{}")
        if u.path == "/exec":
            try:
                r = subprocess.run(["bash", "-lc", body["cmd"]], cwd=body.get("cwd") or str(ROOT), capture_output=True,
                                   text=True, errors="replace", timeout=float(body.get("timeout", 60)),
                                   env={**os.environ, **body.get("env", {})})
                return self._json(200, {"rc": r.returncode, "stdout": r.stdout[-20000:], "stderr": r.stderr[-20000:]})
            except subprocess.TimeoutExpired:
                return self._json(504, {"error": "timeout"})
        if u.path == "/jobs":
            return self._json(200, start_job(body["cmd"], body.get("cwd"), body.get("env")))
        if u.path.startswith("/jobs/") and u.path.endswith("/kill"):
            job = JOBS.get(u.path.split("/")[2])
            if not job:
                return self._json(404, {"error": "no such job"})
            try:
                os.killpg(job["pid"], signal.SIGTERM)
            except ProcessLookupError:
                pass
            return self._json(200, {"ok": True})
        return self._json(404, {"error": "unknown route"})


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    if not TOKEN:
        raise SystemExit("ANIMAGIC_TOKEN is not set; refusing to start an unauthenticated agent")
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    srv.daemon_threads = True
    print(f"animagic agent listening on :{PORT}, root={ROOT}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
