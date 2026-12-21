from types import SimpleNamespace

import httpx
import pytest
from runpod.error import QueryError

from animagic.backends import runpod_backend as module
from animagic.config import Settings


def backend(monkeypatch, **settings):
    b = object.__new__(module.RunPodBackend)
    b.s = Settings(_env_file=None, runpod_network_volume_id='volume-a',
                   runpod_gpu_types='gpu-a,gpu-b', **settings)
    b.state = dict(pod_id='old', token='old-token')
    b._client = None
    old = dict(id='old', name=b.s.runpod_pod_name, desiredStatus='EXITED',
               networkVolumeId='volume-a', gpuCount=1)
    b.rp = SimpleNamespace(get_pods=lambda: [old], get_pod=lambda _: old)
    monkeypatch.setattr(module, '_save_state', lambda state: None)
    monkeypatch.setattr(module.time, 'sleep', lambda _: None)
    return b, old


def test_recorded_id_does_not_adopt_old_same_name_pod(monkeypatch):
    b, _ = backend(monkeypatch)
    b.state['pod_id'] = 'missing-new-pod'
    assert b.find_pod() is None


def test_missing_sdk_volume_field_is_verified_through_rest(monkeypatch):
    b, old = backend(monkeypatch)
    del old['networkVolumeId']
    response = httpx.Response(200, json={'id': 'old', 'networkVolumeId': 'volume-a'},
                              request=httpx.Request('GET', 'https://rest.runpod.io/v1/pods/old'))
    monkeypatch.setattr(module.httpx, 'get', lambda *args, **kwargs: response)
    assert b.require_stopped_pod()['id'] == 'old'


def test_incomplete_rest_volume_metadata_cannot_authorize_replacement(monkeypatch):
    b, old = backend(monkeypatch, runpod_replace_unavailable=True)
    del old['networkVolumeId']
    response = httpx.Response(200, json={'id': 'old'},
                              request=httpx.Request('GET', 'https://rest.runpod.io/v1/pods/old'))
    monkeypatch.setattr(module.httpx, 'get', lambda *args, **kwargs: response)
    with pytest.raises(RuntimeError, match='verify'):
        b.replace_unavailable_pod(old)


@pytest.mark.parametrize('change', [{'desiredStatus': 'RUNNING'}, {'networkVolumeId': 'other'}])
def test_stopped_target_rejects_active_or_wrong_volume(monkeypatch, change):
    b, old = backend(monkeypatch)
    old.update(change)
    with pytest.raises(RuntimeError):
        b.require_stopped_pod()


def test_borrowing_requires_a_running_recorded_gpu_and_matching_volume(monkeypatch):
    b, old = backend(monkeypatch)
    with pytest.raises(RuntimeError, match='running'):
        b.require_running_portable_pod()
    old['desiredStatus'] = 'RUNNING'
    assert b.require_running_portable_pod()['id'] == 'old'
    old['gpuCount'] = 0
    with pytest.raises(RuntimeError, match='running'):
        b.require_running_portable_pod()
    old.update(gpuCount=1, networkVolumeId='wrong')
    with pytest.raises(RuntimeError, match='network volume'):
        b.require_running_portable_pod()


def test_capacity_replacement_preserves_old_and_uses_same_volume(monkeypatch):
    b, old = backend(monkeypatch, runpod_replace_unavailable=True)
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return dict(id='new', desiredStatus='RUNNING', networkVolumeId='volume-a', gpuCount=1)
    b.rp.create_pod = create
    new = b.replace_unavailable_pod(old, log=lambda _: None)
    assert new['id'] == b.state['pod_id'] == 'new'
    assert b.state['retained_pod_ids'] == ['old']
    assert calls[0]['network_volume_id'] == 'volume-a'
    assert calls[0]['volume_in_gb'] == 0
    assert old['desiredStatus'] == 'EXITED'


@pytest.mark.parametrize('enabled,volume', [(False, 'volume-a'), (True, None)])
def test_replacement_requires_opt_in_and_portable_storage(monkeypatch, enabled, volume):
    b, old = backend(monkeypatch, runpod_replace_unavailable=enabled)
    b.s.runpod_network_volume_id = volume
    b.rp.create_pod = lambda **_: pytest.fail('Must not create')
    with pytest.raises(RuntimeError):
        b.replace_unavailable_pod(old)


def test_uncertain_create_cannot_launch_a_duplicate(monkeypatch):
    b, _ = backend(monkeypatch)
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        raise httpx.ReadTimeout('Response lost after submission')
    b.rp.create_pod = create
    with pytest.raises(RuntimeError, match='uncertain'):
        b.create(log=lambda _: None)
    assert len(calls) == 1 and b.state['pending_create']['gpu'] == 'gpu-a'
    with pytest.raises(RuntimeError, match='unresolved'):
        b.create(log=lambda _: None)
    with pytest.raises(RuntimeError, match='pending_create'):
        b.up(log=lambda _: None)
    assert len(calls) == 1


def test_only_definitive_capacity_error_advances_gpu_fallback(monkeypatch):
    b, _ = backend(monkeypatch)
    calls = []
    def create(**kwargs):
        calls.append(kwargs['gpu_type_id'])
        if len(calls) == 1:
            raise QueryError('There are no instances currently available', 'redacted')
        return dict(id='new')
    b.rp.create_pod = create
    b.create(log=lambda _: None)
    assert calls == ['gpu-a', 'gpu-b'] and 'pending_create' not in b.state


def test_up_refuses_reachable_cpu_recovery_pod(monkeypatch):
    b, old = backend(monkeypatch)
    old.update(desiredStatus='RUNNING', gpuCount=0)
    b.wait_agent = lambda _: SimpleNamespace(health=lambda: {'gpu': None})
    b.ensure_setup = lambda _: pytest.fail('Must not set up inference')
    with pytest.raises(RuntimeError, match='no GPU'):
        b.up(log=lambda _: None)


@pytest.mark.parametrize('cached', [True, False])
def test_inference_client_refuses_cpu_even_with_cached_setup_markers(monkeypatch, cached):
    b, old = backend(monkeypatch)
    old.update(desiredStatus='RUNNING', gpuCount=0)
    client = SimpleNamespace(health=lambda: {'gpu': None, 'markers': {'.setup_done': True}})
    b._client = client if cached else None
    b.wait_agent = lambda *args, **kwargs: client
    b.ensure_setup = lambda _: pytest.fail('Must not set up inference')
    with pytest.raises(RuntimeError, match='No GPU'):
        b.client(log=lambda _: None)
    assert b.client(log=lambda _: None, ensure_setup=False) is client


def test_new_pod_attachment_is_verified_before_setup(monkeypatch):
    b, _ = backend(monkeypatch)
    b.find_pod = lambda: None
    b.create = lambda _: {'id': 'new', 'networkVolumeId': 'wrong'}
    b.wait_agent = lambda _: pytest.fail('Must verify storage first')
    with pytest.raises(RuntimeError, match='configured network volume'):
        b.up(log=lambda _: None)


def test_state_update_is_private_and_atomic(tmp_path, monkeypatch):
    # Use the real helper, independent of the backend fixture's mock.
    path = tmp_path / '.runpod_state.json'
    monkeypatch.setattr(module, 'STATE_FILE', path)
    module._save_state({'pod_id': 'new', 'token': 'test-only'})
    assert path.stat().st_mode & 0o777 == 0o600
    assert not path.with_suffix('.tmp').exists()
