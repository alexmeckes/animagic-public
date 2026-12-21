import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import types

import pytest
from animagic.remote import skintokens_bpy_start as startup


SOURCE = b'''from dataclasses import dataclass
from ..model.tokenrig import TokenRig
@dataclass
class TensorPacket:
    count: int = 0
def get_model(ckpt_path: str) -> TokenRig:
    model = TokenRig.load_from_system_checkpoint(checkpoint_path=ckpt_path)
    return model
'''


def test_adapter_defers_model_but_preserves_packet_identity_and_model_factory(monkeypatch):
    # No model module exists while spec starts. get_model still imports and
    # calls the real factory once it is requested; packet identity is unchanged.
    code = startup.lazy_spec(SOURCE, hashlib.sha256(SOURCE).hexdigest())
    spec = types.ModuleType('fixture.server.spec'); spec.__package__ = 'fixture.server'
    monkeypatch.setitem(sys.modules, spec.__name__, spec)
    exec(code, spec.__dict__)
    assert spec.TensorPacket(3).count == 3
    assert spec.TensorPacket.__module__ == 'fixture.server.spec'
    assert 'TokenRig' not in spec.__dict__
    tokenrig = types.ModuleType('fixture.model.tokenrig')
    tokenrig.TokenRig = types.SimpleNamespace(load_from_system_checkpoint=lambda **kw: kw)
    monkeypatch.setitem(sys.modules, tokenrig.__name__, tokenrig)
    assert spec.get_model('same.ckpt') == {'checkpoint_path':'same.ckpt'}


def test_adapter_rejects_unknown_upstream_before_execution():
    with pytest.raises(RuntimeError, match='Unrecognized'):
        startup.lazy_spec(SOURCE)
    changed = SOURCE.replace(b'    model =', b'    another =')
    with pytest.raises(RuntimeError, match='contract changed'):
        startup.lazy_spec(changed, hashlib.sha256(changed).hexdigest())


def test_parser_adapter_rejects_unknown_source():
    with pytest.raises(RuntimeError,match='Unrecognized SkinTokens bpy.py'):
        startup.fixed_parser(b'unknown source')


def test_parser_validated_before_heavy_imports(tmp_path,monkeypatch):
    server=tmp_path/'src/server';server.mkdir(parents=True);(server/'spec.py').write_bytes(SOURCE)
    parser=tmp_path/'src/rig_package/parser';parser.mkdir(parents=True);(parser/'bpy.py').write_bytes(b'unknown')
    monkeypatch.setattr(startup,'lazy_spec',lambda _: 'unused')
    monkeypatch.setattr(startup,'load_adapter',lambda *args:pytest.fail('Must validate first'))
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(RuntimeError,match='Unrecognized SkinTokens bpy.py'):
        startup.serve(tmp_path,'lazy')


def test_adapter_module_has_original_import_identity(tmp_path,monkeypatch):
    parent=types.ModuleType('adapter_fixture');parent.__path__=[]
    monkeypatch.setitem(sys.modules,'adapter_fixture',parent)
    path=tmp_path/'child.py';path.write_text('answer = 41')
    try:
        module=startup.load_adapter('adapter_fixture.child',path,'answer = 42')
        assert module is parent.child and sys.modules['adapter_fixture.child'] is module
        assert module.answer==42 and path.read_text()=='answer = 41'
    finally:
        sys.modules.pop('adapter_fixture.child',None)


def test_ready_service_reused_without_claiming_it_is_lazy(tmp_path, monkeypatch):
    monkeypatch.setattr(startup, 'ping', lambda _: True)
    monkeypatch.setattr(startup.subprocess, 'Popen', lambda *a,**k: pytest.fail('Must reuse'))
    report = startup.ensure_service(root=tmp_path, python=sys.executable,
        state=tmp_path/'state', receipt=tmp_path/'receipt.json')
    assert report['reused'] and report['service_mode'] == 'unverified_existing'


def test_timed_out_child_is_terminated_and_diagnostic_is_preserved(tmp_path, monkeypatch):
    real_popen = subprocess.Popen; children = []
    def launch(*args, **kwargs):
        p = real_popen([sys.executable, '-c', 'import time; time.sleep(60)'], **kwargs)
        children.append(p); return p
    monkeypatch.setattr(startup.subprocess, 'Popen', launch)
    monkeypatch.setattr(startup, 'ping', lambda _: False)
    try:
        with pytest.raises(TimeoutError):
            startup.ensure_service(root=tmp_path, python=sys.executable, state=tmp_path/'state',
                receipt=tmp_path/'receipt.json', timeout=.1)
        assert children[0].poll() is not None
        report = json.loads((tmp_path/'receipt.json').read_text())
        assert report['status'] == 'failed' and report['new_predictions'] == 0
        assert Path(report['log']).exists()
    finally:
        for child in children:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL); child.wait()


def test_early_service_exit_fails_immediately(tmp_path, monkeypatch):
    monkeypatch.setattr(startup,'ping',lambda _:False)
    monkeypatch.setattr(startup.subprocess,'Popen',lambda *a,**kw:types.SimpleNamespace(
        pid=12345, returncode=9, poll=lambda:9))
    with pytest.raises(RuntimeError,match='code 9'):
        startup.ensure_service(root=tmp_path,python=sys.executable,state=tmp_path/'state',
            receipt=tmp_path/'receipt.json')
    assert json.loads((tmp_path/'receipt.json').read_text())['status'] == 'failed'


@pytest.mark.parametrize('lazy',[False,True])
def test_backend_gates_inference_on_startup_and_retains_failure_log(tmp_path,lazy):
    from animagic.backends.runpod_backend import RunPodBackend
    commands = []; downloads = []
    class Client:
        def put(self,*args): pass
        def job(self,cmd,**kwargs): commands.append(cmd); return 'test-job'
        def wait_job(self,*args,**kwargs): raise RuntimeError('later export failed')
        def job_status(self,*args,**kwargs): return {'log_tail':'startup and failure evidence'}
        def exists(self,path): return True
        def get(self,remote,local): downloads.append(remote); local.write_text('{}')
    backend = object.__new__(RunPodBackend)
    backend.s = types.SimpleNamespace(runpod_lazy_bpy_start=lazy,hf_token=None)
    backend.client = lambda **kw: Client()
    with pytest.raises(RuntimeError,match='later export failed'):
        backend.rig(tmp_path/'input.glb',tmp_path/'out',use_skeleton=True,log_dir=tmp_path/'logs')
    command = commands[0]
    assert command.endswith('--use_transfer --use_skeleton')
    assert ' && /workspace/venvs/skintokens/bin/python demo.py' in command
    assert ('skintokens_bpy_start.py' in command) == lazy
    assert (tmp_path/'logs/runpod_rig.log').read_text() == 'startup and failure evidence'
    assert bool(downloads) == lazy


def test_proxy_upload_retry_replays_identical_bytes(tmp_path,monkeypatch):
    import httpx
    from animagic.backends import runpod_backend as backend
    requests = []
    def handler(request):
        requests.append(request)
        return httpx.Response(404 if len(requests)<3 else 200,json={'ok':True})
    client = object.__new__(backend.AgentClient)
    client.c = httpx.Client(base_url='http://pod.test',transport=httpx.MockTransport(handler))
    monkeypatch.setattr(backend.time,'sleep',lambda _:None)
    path = tmp_path/'mesh.glb'; path.write_bytes(b'complete mesh bytes')
    assert client.put(path,'/workspace/mesh.glb') == {'ok':True}
    assert len(requests)==3
    assert all(r.method=='PUT' and r.content==path.read_bytes() for r in requests)


def test_job_submission_is_not_retried_after_proxy_failure():
    import httpx
    from animagic.backends.runpod_backend import AgentClient
    requests = []
    def handler(request):
        requests.append(request); return httpx.Response(502)
    client = object.__new__(AgentClient)
    client.c = httpx.Client(base_url='http://pod.test',transport=httpx.MockTransport(handler))
    with pytest.raises(httpx.HTTPStatusError): client.job('do not duplicate paid work')
    assert len(requests)==1


def test_shared_launcher_quotes_receipt_and_preserves_legacy_budget():
    import shlex
    from animagic.backends.runpod_backend import RunPodBackend
    backend=object.__new__(RunPodBackend);backend.s=types.SimpleNamespace(runpod_lazy_bpy_start=True)
    uploads=[];client=types.SimpleNamespace(put=lambda *args:uploads.append(args))
    receipt="/workspace/space and 'quote/startup.json"
    cmd=backend.bpy_start_command(client,receipt,legacy_attempts=300)
    assert shlex.split(cmd)[-1]==receipt and len(uploads)==1
    backend.s.runpod_lazy_bpy_start=False
    cmd=backend.bpy_start_command(client,receipt,legacy_attempts=300)
    assert 'seq 1 300' in cmd and len(uploads)==1
