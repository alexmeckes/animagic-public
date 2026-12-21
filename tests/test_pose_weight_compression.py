import numpy as np
import pytest
from experiments.pose_weight_compression import compress,truncate


def example():
    verts=np.array([[0.,0,0],[1,0,0],[0,0,0]])
    heads=np.zeros((6,3));weights=np.tile([.24,.23,.22,.21,.06,.04],(3,1));R=np.tile(np.eye(3),(3,6,1,1));t=np.zeros((3,6,3));t[1,4,0]=10;t[2,5,1]=10
    return verts,heads,weights,R,t,np.array([0,1,0])


def test_preserves_small_but_motion_important_influences_and_seams():
    args=example();out,report=compress(*args)
    assert np.allclose(out.sum(1),1) and (out>=0).all() and ((out>0).sum(1)<=4).all()
    assert np.array_equal(out[0],out[2])
    assert np.allclose(out[:,4:],[.06,.04],atol=1e-7)
    assert report['after_mean_squared_error']<report['before_mean_squared_error']*1e-6
    assert not np.allclose(out,truncate(args[2]))


def test_refuses_to_average_ambiguous_seam_weights():
    v,h,w,R,t,i=example();w[2]=w[2,::-1]
    with pytest.raises(ValueError,match='different positions or dense weights'):compress(v,h,w,R,t,i)


def test_seam_runner_does_not_reuse_another_prediction(tmp_path,monkeypatch):
    import json
    from experiments import exp_skintokens_seams as module
    base=tmp_path/'base';out=tmp_path/'out';base.mkdir();out.mkdir()
    (base/'prediction_raw.npz').write_bytes(b'new prediction')
    (out/'complete.json').write_text('{}');(out/'protocol.json').write_text(json.dumps({'raw_sha256':'other prediction'}))
    monkeypatch.setattr(module,'RunPodBackend',lambda *a:pytest.fail('Must reject before starting GPU'))
    with pytest.raises(RuntimeError,match='another prediction'):module.main(out,base)
