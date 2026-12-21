import json
import numpy as np
import pytest
from animagic import direct_motion as module
from animagic.rig import RigData
from animagic.stages.contact_cleanup import fk


def inputs(tmp_path,monkeypatch):
    names=['Root','Hip','L_Thigh','L_Calf','L_Foot','R_Thigh','R_Calf','R_Foot']
    heads=np.array([[0,0,0],[0,0,1],[.2,0,.9],[.2,0,.5],[.2,0,.1],[-.2,0,.9],[-.2,0,.5],[-.2,0,.1]])
    verts=np.array([[sign*.2,y,z] for sign in [1,-1] for y in np.linspace(-.05,.05,5) for z in [0,.025,.05]])
    weights=np.zeros((30,8));weights[:15,4]=1;weights[15:,7]=1
    rig=RigData(verts,verts.copy(),np.array([[0,1,2],[4,5,6]]),weights,heads,heads+[0,0,.1],np.repeat(np.eye(3)[None],8,0),np.array([-1,0,1,2,3,1,5,6]),np.eye(4),names,[])
    monkeypatch.setattr(module,'load_rig',lambda p:rig);rp=tmp_path/'rig.npz';rp.write_bytes(b'rig fixture')
    local=np.zeros((25,8,3));local[:,3,0]=.2*np.sin(np.arange(25)*2*np.pi/12);local[:,6,0]=-.2*np.sin(np.arange(25)*2*np.pi/12)
    R,t=fk(rig,local,np.zeros((25,3)));source=tmp_path/'source.npz';np.savez(source,R=R,P=t+heads,heads=heads,names=names,fps=24.,period_frames=12.)
    m={'bones':{'Hip':'Hip','L_Foot':'L_Foot','R_Foot':'R_Foot'},'segments':[[s+'_'+a,s+'_'+b,s+'_'+a,s+'_'+b] for s in 'LR' for a,b in [('Thigh','Calf'),('Calf','Foot')]],'left_hips':['L_Thigh','R_Thigh'],'sole_max_z':.06}
    mp=tmp_path/'mapping.json';mp.write_text(json.dumps(m));return rp,source,mp,m


def test_direct_retarget_preserves_direction_timing_closure_and_inputs(tmp_path,monkeypatch):
    rig,source,mapping,_=inputs(tmp_path,monkeypatch);before=source.read_bytes();out=tmp_path/'result'
    report=module.retarget_run(rig,source,mapping,out)
    assert report['frames']==61 and report['output_period_seconds']==.5
    assert max(report['segment_direction_max_error_deg'].values())<1e-4
    z=np.load(out/'motion.npz');assert np.array_equal(z['R'][0],z['R'][-1]) and np.array_equal(z['t'][0],z['t'][-1])
    assert source.read_bytes()==before and (out/'motion.bvh').exists()
    with pytest.raises(FileExistsError):module.retarget_run(rig,source,mapping,out)


def test_direct_retarget_rejects_missing_mapping_and_invalid_timing(tmp_path,monkeypatch):
    rig,source,mapping,m=inputs(tmp_path,monkeypatch)
    with pytest.raises(ValueError,match='timing'):module.retarget_run(rig,source,mapping,tmp_path/'bad',fps=0)
    m['bones']['missing']='Hip';mapping.write_text(json.dumps(m))
    with pytest.raises(ValueError,match='target'):module.retarget_run(rig,source,mapping,tmp_path/'bad')
