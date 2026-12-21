"""Conditioned trial must retain the same no-resampling guarantees."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from experiments import exp_skintokens_conditioned as experiment
from animagic.backends.runpod_backend import RunPodBackend as RealBackend


class Client:
    def __init__(self, source, state, marker=False):
        self.source=source;self.state=state;self.marker=marker;self.submissions=0;self.commands=[]
    def health(self):return {'markers':{'.skintokens_done':True}}
    def exec(self,*args,**kwargs):return {'rc':0,'stdout':experiment.sha256(self.source)+' input.glb'}
    def put(self,*args):pass
    def job_status(self,jid,**kwargs):return {**self.state,'id':jid,'log_tail':''}
    def exists(self,path):return self.marker
    def job(self,*args,**kwargs):self.commands.append(args[0]);self.submissions+=1;return 'retry'
    def wait_job(self,*args,**kwargs):raise RuntimeError('simulated terminal failure')


def setup(tmp_path,monkeypatch,state,marker=False):
    source=tmp_path/'source.glb';source.write_bytes(b'fixed model')
    out=tmp_path/'out';out.mkdir();(out/'job.json').write_text(json.dumps({'id':'old'}))
    client=Client(source,state,marker)
    class Backend:
        stopped=False
        def __init__(self,*args):self.state={'pod_id':'test'};self.s=SimpleNamespace(runpod_lazy_bpy_start=True)
        bpy_start_command=RealBackend.bpy_start_command
        def find_pod(self):return {'desiredStatus':'EXITED' if self.stopped else 'RUNNING'}
        def up(self,**kwargs):pass
        def client(self,**kwargs):return client
        def stop(self):self.stopped=True
    backend=Backend();monkeypatch.setattr(experiment,'RunPodBackend',lambda settings:backend)
    return source,out,client,backend


def test_unknown_job_without_receipt_never_resubmits(tmp_path,monkeypatch):
    source,out,client,backend=setup(tmp_path,monkeypatch,{'status':'unknown','rc':None})
    with pytest.raises(RuntimeError):experiment.main(source,out,'/workspace/test',123)
    assert client.submissions==0 and backend.stopped
    assert json.loads((out/'last_job_status.json').read_text())['status']=='unknown'


def test_verified_startup_failure_allows_only_one_retry(tmp_path,monkeypatch):
    source,out,client,backend=setup(tmp_path,monkeypatch,{'status':'unknown','rc':None})
    (out/'last_job_status.json').write_text(json.dumps({'id':'old','status':'failed','rc':7}))
    with pytest.raises(RuntimeError):experiment.main(source,out,'/workspace/test',123)
    assert client.submissions==1 and backend.stopped
    assert 'skintokens_bpy_start.py' in client.commands[0]
    assert ' && /workspace/venvs/skintokens/bin/python -u ' in client.commands[0]
    assert (out/'startup_retry.json').exists()
    client.state={'status':'failed','rc':7}
    with pytest.raises(RuntimeError,match='prediction/job'):experiment.main(source,out,'/workspace/test',123)
    assert client.submissions==1


def test_prediction_marker_forbids_startup_resampling(tmp_path,monkeypatch):
    source,out,client,backend=setup(tmp_path,monkeypatch,{'status':'failed','rc':7},marker=True)
    with pytest.raises(RuntimeError,match='prediction/job'):experiment.main(source,out,'/workspace/test',123)
    assert client.submissions==0 and backend.stopped


def test_completed_directory_cannot_silently_reuse_another_character(tmp_path,monkeypatch):
    source,out,client,backend=setup(tmp_path,monkeypatch,{'status':'done','rc':0})
    (out/'complete.json').write_text('{}')
    (out/'protocol.json').write_text(json.dumps({'source_sha256':experiment.sha256(source),'seed':123}))
    source.write_bytes(b'different character')
    with pytest.raises(RuntimeError,match='different input or seed'):experiment.main(source,out,'/workspace/test',123)
    assert client.submissions==0 and not backend.stopped


def test_recovered_prediction_is_reused_without_starting_gpu(tmp_path, monkeypatch):
    source, out, client, backend = setup(tmp_path, monkeypatch, {'status':'failed','rc':1})
    (out/'protocol.json').write_text(json.dumps({'source_sha256':experiment.sha256(source),'seed':123}))
    artifact=out/'conditioning.json';artifact.write_text(json.dumps({'output_preserves_conditioning':True}))
    (out/'prediction_complete.json').write_text(json.dumps({'artifacts':{'conditioning.json':experiment.sha256(artifact)}}))
    experiment.main(source,out,'/workspace/test',123)
    assert client.submissions==0 and not backend.stopped
    artifact.write_text('{}')
    with pytest.raises(RuntimeError,match='changed or are missing'):
        experiment.main(source,out,'/workspace/test',123)
    assert not backend.stopped


def test_failed_export_retains_raw_prediction_before_stopping(tmp_path, monkeypatch):
    source,out,client,backend=setup(tmp_path,monkeypatch,{'status':'failed','rc':1},marker=True)
    def get(remote,local):
        assert not backend.stopped
        Path(local).write_bytes(b'saved output')
    client.get=get
    with pytest.raises(RuntimeError,match='simulated terminal failure'):
        experiment.main(source,out,'/workspace/test',123)
    receipt=json.loads((out/'failure_artifacts.json').read_text())
    assert 'raw_prediction.pt' in receipt['artifacts'] and backend.stopped
    assert client.submissions==0
