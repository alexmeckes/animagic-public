import json
import numpy as np
import pytest
from animagic import replay as module
from animagic.config import Settings
from test_rig_quality import clean_rig


def test_unqualified_replay_stops_before_recovery_or_export(tmp_path,monkeypatch):
    paths=[]
    for name in ['rig.npz','rig.glb','tracks.npz','cameras.json']:
        p=tmp_path/name;p.write_text('{}');paths.append(p)
    monkeypatch.setattr(module,'load_rig',lambda p:clean_rig())
    monkeypatch.setattr(module,'qualify',lambda *a,**k:{'status':'needs_review','report':'failed-rig.json'})
    data={'fps':24.,'tracks':np.zeros((6,2,2)),'visibility':np.ones((6,2)), 'vert_idx':np.array([0,1]),'observation_mask':np.ones((6,2),bool)}
    monkeypatch.setattr(module,'load_tracks',lambda p:data)
    def inspect(rig,tracks,out):
        out.write_text(json.dumps({'bones':[],'mask_provenance':'stored'}))
        return {'report':str(out)}
    monkeypatch.setattr(module,'inspect_observations',inspect)
    def forbidden(*a,**k):pytest.fail('Failed qualification must precede all fitting/export work')
    monkeypatch.setattr(module,'recover_views',forbidden)
    monkeypatch.setattr(module,'export_skeletal',forbidden)
    out=tmp_path/'result';report=module.replay(Settings(),*paths,out)
    assert report['stopped_at']=='rig_qualification'
    assert report['status']=='needs_review' and not report['export']
    with pytest.raises(FileExistsError):module.replay(Settings(),*paths,out)
