import numpy as np
import pytest
import torch
from animagic.character_profile import load_profile, probe_poses, MotionPrior
from animagic.recovery_benchmark import withhold
from animagic.stages.contact_cleanup import fk
from test_ik import two_bone_rig
from test_rig_quality import clean_rig


def test_wrong_hierarchy_cannot_be_declared_anatomical_chain():
    rig=clean_rig()
    with pytest.raises(ValueError,match='connected'):
        load_profile({'version':1,'provenance':'test','chains':[{'name':'bad','bones':['root','left','right'],'axis':[1,0,0]}]},rig)


def test_nonfinite_hinge_rejected():
    rig=clean_rig()
    with pytest.raises(ValueError,match='hinge'):
        load_profile({'version':1,'provenance':'test','chains':[],'hinges':{'left':{'axis':[float('nan'),0,0],'limits_deg':[0,100]}}},rig)


def test_hinge_prior_preserves_valid_bend_and_detects_sideways_bend():
    rig=clean_rig();profile={'version':1,'name':'test','provenance':'fixture','chains':[], 'hinges':{'left':{'axis':[1,0,0],'limits_deg':[0,140]}}}
    prior=MotionPrior(rig,profile)
    for axis in [0,1]:
        aa=torch.zeros((4,rig.n_bones,3),dtype=torch.float64);aa[:,1,axis]=1;aa.requires_grad_(True)
        value=prior(aa,None,None);value.backward()
        assert torch.isfinite(aa.grad).all()
        if axis==0: assert value==0
        else: assert value>0


def test_hidden_mixed_vertices_have_no_solver_coordinate_leak():
    xy=np.ones((9,5,2));mask=np.ones((9,5),bool);cols=np.array([True,False,True,False,False])
    hidden,newmask=withhold(xy,mask,cols,3,6)
    assert not newmask[3:6,cols].any() and not hidden[3:6,cols].any()
    assert hidden[:3].all() and hidden[6:].all()
    assert xy.all() and mask.all()


def test_shared_recovery_supplies_frame_map_and_keeps_stage_artifacts(tmp_path):
    from animagic.config import Settings
    from animagic.recovery import recover_views
    from test_ik import side_camera
    rig=two_bone_rig(n=20);cam=side_camera()
    view={'cams':cam,'vert_idx':np.arange(20),'tracks':np.repeat(cam.project(rig.verts_world)[None],6,axis=0),'visibility':np.ones((6,20))}
    profile={'version':1,'name':'test','provenance':'fixture','chains':[], 'hinges':{'child':{'axis':[1,0,0],'limits_deg':[0,140]}}}
    R,t,d=recover_views(rig,[view],6,24,tmp_path, __import__('animagic.config',fromlist=['Settings']).Settings(ik_iters=3,two_pass=True,cleanup='none'),np.array([0,-1,0]),profile)
    assert np.isfinite(R).all() and np.isfinite(t).all()
    for name in ['first_pass.npz','refined.npz','motion.npz','motion.bvh','motion_diagnostics.json']:
        assert (tmp_path/name).exists()


def test_profile_probes_skip_helper_branch():
    from copy import deepcopy
    rig=clean_rig();rig.bone_names=['hip','knee','ankle'];rig.parents=np.array([-1,0,1])
    # Add a helper branch ahead of ankle in storage order.
    rig.bone_names=['hip','knee','twist','ankle'];rig.parents=np.array([-1,0,1,1])
    rig.heads=np.vstack([rig.heads[:2],rig.heads[1],rig.heads[2]])
    profile=load_profile({'version':1,'provenance':'fixture','chains':[{'name':'leg','bones':['hip','knee','ankle'],'axis':[1,0,0]}]},rig)
    local,names=probe_poses(rig,profile)
    assert not local[:,2].any()
    landing=local[names.index('leg_landing')]
    assert landing[1,0]>0 and landing[3,0]<0
