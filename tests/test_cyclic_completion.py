import numpy as np
import pytest
from animagic.rig import RigData
from animagic.cyclic_completion import complete
from animagic.stages.contact_cleanup import fk


def fixture():
    heads=np.array([[0,0,0],[1,0,0],[1,0,1],[-1,0,0],[-1,0,1]],float)
    verts=np.repeat(heads[1:],8,axis=0)
    rig=RigData(verts,verts.copy(),np.zeros((0,3),int),np.repeat(np.eye(5)[1:],8,axis=0),heads,
                heads+[0,0,1],np.repeat(np.eye(3)[None],5,0),np.array([-1,0,1,0,3]),np.eye(4),
                ['root','L_arm','L_hand','R_arm','R_hand'],[])
    T=48;period=12;phase=2*np.pi*np.arange(T)/period;local=np.zeros((T,5,3))
    local[:,1,1]=.4*np.sin(phase);local[:,2,1]=.5+.2*np.cos(phase)
    local[:,3,1]=.4*np.sin(phase);local[:,4,1]=-.5+.2*np.cos(phase)
    R,t=fk(rig,local,np.zeros((T,3)))
    view=dict(tracks=np.zeros((T,32,2)),visibility=np.ones((T,32)),observation_mask=np.ones((T,32),bool),vert_idx=np.arange(32))
    return rig,local,R,t,view


def test_fully_observed_motion_is_byte_exact():
    rig,_,R,t,view=fixture();a,b,report=complete(rig,R,t,[view],12,[['L_arm','R_arm']])
    assert np.array_equal(a,R) and np.array_equal(b,t) and not report['changes']


def test_gap_uses_same_limb_observed_cycles_and_ignores_missing_poses():
    rig,local,R,t,view=fixture();view['observation_mask'][18:24,16:]=False
    broken=local.copy();broken[18:24,3:]=1.2;badR,badt=fk(rig,broken,np.zeros((48,3)))
    a,b,report=complete(rig,badR,badt,[view],12,[['L_arm','R_arm']])
    np.testing.assert_allclose(a,R,atol=1e-12);np.testing.assert_allclose(b,t,atol=1e-12)
    assert report['changes'][0]['mode']=='same_limb_other_cycles'
    broken[18:24,3:]=-2.;badR,badt=fk(rig,broken,np.zeros((48,3)))
    c,d,_=complete(rig,badR,badt,[view],12,[['L_arm','R_arm']])
    np.testing.assert_allclose(c,a,atol=1e-12);np.testing.assert_allclose(d,b,atol=1e-12)


def test_absent_limb_uses_opposite_phase_and_preserves_donor():
    rig,local,R,t,view=fixture();view['observation_mask'][:,16:]=False
    broken=local.copy();broken[:,3:]=0;badR,badt=fk(rig,broken,np.zeros((48,3)))
    a,b,report=complete(rig,badR,badt,[view],12,[['L_arm','R_arm']])
    np.testing.assert_allclose(a,R,atol=1e-12);np.testing.assert_allclose(b,t,atol=1e-12)
    assert np.array_equal(a[:,:3],badR[:,:3]) and report['changes'][0]['mode']=='opposite_limb_half_cycle'


def test_insufficient_phase_coverage_abstains():
    rig,_,R,t,view=fixture();view['observation_mask'][:]=False;view['observation_mask'][::12,:16]=True
    a,b,report=complete(rig,R,t,[view],12,[['L_arm','R_arm']])
    assert np.array_equal(a,R) and np.array_equal(b,t)
    assert len(report['changes'])==2 and all(not c['applied'] for c in report['changes'])


def test_invalid_period_or_anatomical_pair_rejected():
    rig,_,R,t,view=fixture()
    with pytest.raises(ValueError,match='period'):complete(rig,R,t,[view],np.nan,[['L_arm','R_arm']])
    with pytest.raises(ValueError,match='pair'):complete(rig,R,t,[view],12,[['L_arm','unknown']])


def test_gap_anchors_match_observed_velocity_without_reading_missing_poses():
    from animagic.cyclic_completion import anchor_gaps
    from scipy.spatial.transform import Rotation
    local=np.zeros((32,3));local[:,0]=np.arange(32)*.02
    observed=np.ones(32,bool);observed[:3]=False;observed[12:17]=False;observed[-3:]=False
    expected=Rotation.from_rotvec(local).as_matrix();corrupt=local.copy();corrupt[~observed]=2
    predicted=np.repeat(np.eye(3)[None],32,axis=0)
    actual=anchor_gaps(predicted,corrupt,observed)
    np.testing.assert_allclose(actual[~observed],expected[~observed],atol=1e-12)
    assert np.array_equal(actual[observed],predicted[observed])


def test_overlapping_subtrees_rejected():
    rig,_,R,t,view=fixture()
    with pytest.raises(ValueError,match='disjoint'):
        complete(rig,R,t,[view],12,[['L_arm','R_arm'],['L_hand','R_hand']])


def test_saved_completion_pins_inputs_and_cannot_overwrite(tmp_path,monkeypatch):
    import json
    from animagic import completion as module
    rig,_,R,t,view=fixture();monkeypatch.setattr(module,'load_rig',lambda p:rig)
    rigpath=tmp_path/'rig.npz';rigpath.write_bytes(b'fixture rig')
    motion=tmp_path/'motion.npz';np.savez(motion,R=R,t=t,fps=24.,bone_names=rig.bone_names)
    observations=tmp_path/'observations.npz';np.savez(observations,**view,fps=24.)
    profile=tmp_path/'profile.json';profile.write_text(json.dumps({'coordinates':'X-left Z-up','action':'alternating_cyclic','period_frames':12,'period_source':'synthetic fixture cadence','pairs':[['L_arm','R_arm']]}))
    out=tmp_path/'out';report=module.complete_saved(rigpath,motion,observations,profile,out)
    assert report['frozen_bone_frames_exact'] and str(profile.resolve()) in report['input_hashes']
    assert (out/'motion.bvh').is_file() and np.array_equal(np.load(out/'motion.npz')['R'],R)
    with pytest.raises(FileExistsError):module.complete_saved(rigpath,motion,observations,profile,out)
    np.savez(observations,**view,fps=30.)
    with pytest.raises(ValueError,match='frame intervals'):module.complete_saved(rigpath,motion,observations,profile,tmp_path/'bad')
