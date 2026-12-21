"""Exercise the pod agent locally: it is stdlib-only, so it runs anywhere."""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from animagic.backends.runpod_backend import AgentClient

AGENT = Path(__file__).resolve().parents[1] / "animagic" / "remote" / "runpod_agent.py"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def agent(tmp_path):
    port = _free_port()
    env = {**os.environ, "ANIMAGIC_TOKEN": "t0k", "ANIMAGIC_AGENT_PORT": str(port), "ANIMAGIC_ROOT": str(tmp_path / "root")}
    proc = subprocess.Popen([sys.executable, str(AGENT)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    client = AgentClient(f"http://127.0.0.1:{port}", "t0k")
    for _ in range(50):
        try:
            client.health()
            break
        except Exception:  # noqa: BLE001
            time.sleep(0.1)
    else:
        proc.kill()
        raise RuntimeError("agent did not start")
    yield client, tmp_path
    proc.kill()


def test_auth_required(agent):
    client, _ = agent
    bad = AgentClient(client.base_url, "wrong")
    with pytest.raises(Exception):
        bad.health()


def test_files_exec_jobs(agent):
    client, tmp = agent
    src = tmp / "in.bin"
    src.write_bytes(os.urandom(3 * 1024 * 1024 + 17))
    assert client.put(src, "data/in.bin")["bytes"] == src.stat().st_size
    assert client.exists("data/in.bin")
    r = client.exec("wc -c < data/in.bin")
    assert r["rc"] == 0 and int(r["stdout"].strip()) == src.stat().st_size
    jid = client.job("sleep 0.5; echo working; cp data/in.bin data/out.bin; echo done")
    st = client.wait_job(jid, timeout=30, poll=0.2)
    assert st["status"] == "done" and "done" in st["log_tail"]
    out = client.get("data/out.bin", tmp / "out.bin")
    assert out.read_bytes() == src.read_bytes()
    jid = client.job("echo boom; exit 3")
    with pytest.raises(Exception, match="failed"):
        client.wait_job(jid, timeout=30, poll=0.2)


@pytest.mark.parametrize("return_code", [0, 7])
def test_job_finishes_when_log_close_exceeds_quota(tmp_path, monkeypatch, return_code):
    import errno
    import importlib.util
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("quota_test_agent", AGENT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)

    class FullLog:
        def close(self):
            raise OSError(errno.EDQUOT, "Disk quota exceeded")

    class ImmediateThread:
        def __init__(self, target, **kwargs):
            self.target = target

        def start(self):
            self.target()

    monkeypatch.setattr(module, "open", lambda *args, **kwargs: FullLog(), raising=False)
    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: SimpleNamespace(pid=123, wait=lambda: return_code))
    monkeypatch.setattr(module.threading, "Thread", ImmediateThread)
    job = module.start_job("unused by stub", None, None)
    assert job["status"] == ("done" if return_code == 0 else "failed")
    assert job["rc"] == return_code
    assert job["finished"] is not None
    assert "Disk quota exceeded" in job["log_error"]
