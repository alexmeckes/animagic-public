import json
import numpy as np
import pytest
from animagic.contact_recovery import RecoveryProfile,correction_basis,Model,solve,read_profile
from animagic.measurements import digest
from test_rig_quality import clean_rig


def profile(tmp_path):
    camera=tmp_path/'camera.json';mat=np.eye(4);mat[2,3]=5
    camera.write_text(json.dumps({'cameras':{'test':dict(matrix_world=mat.tolist(),resolution=[96,64],lens_mm=35,
        sensor_width_mm=36,sensor_height_mm=24,sensor_fit='AUTO',shift_x=0,shift_y=0)}}))
    source=tmp_path/'source';source.write_bytes(b'test')
    return RecoveryProfile.model_validate(dict(rig_sha256='0'*64,source=dict(path=str(source),sha256=digest(source)),
        camera=dict(path=str(camera),sha256=digest(camera)),camera_view='test',fps=24,frames=12,settled_from=8,
        regions={'sole':list(range(6))},observations=[dict(frame=0,point='root',uv=[48,12],sigma_px=10,split='fit'),
        dict(frame=7,point='root',uv=[48,12],sigma_px=10,split='heldout')],supports=[dict(region='sole',start=0,end=11,tolerance=.01)],
        floor_z=0,joint_limits_deg={'root':20},adam_steps=5,lbfgs_steps=3,assumptions=['Synthetic geometric test']))


def test_correction_basis_partition_and_settled_boundary(tmp_path):
    p=profile(tmp_path);B=correction_basis(p)
    np.testing.assert_allclose(B.sum(1),1)
    np.testing.assert_allclose(B[8:],np.repeat(B[8:9],4,axis=0))


def test_bad_profile_names_and_changed_files_fail_before_recovery(tmp_path):
    p=profile(tmp_path);rigpath=tmp_path/'rig';rigpath.write_bytes(b'rig')
    p.rig_sha256=digest(rigpath);f=tmp_path/'profile.json';f.write_text(p.model_dump_json())
    read_profile(f,clean_rig(),rigpath)
    p.joint_limits_deg={'missing':10};f.write_text(p.model_dump_json())
    with pytest.raises(ValueError,match='Unknown correction joint'):read_profile(f,clean_rig(),rigpath)
    p.joint_limits_deg={'root':20};f.write_text(p.model_dump_json());p.camera.path.write_text('{}')
    with pytest.raises(ValueError,match='changed'):read_profile(f,clean_rig(),rigpath)


def test_heldout_targets_do_not_change_solution_and_inactive_joints_stay_fixed(tmp_path):
    torch=pytest.importorskip('torch')
    p=profile(tmp_path);rig=clean_rig();L=np.tile(np.eye(3),(12,3,1,1));root=np.tile(rig.heads[0],(12,1));root[:,2]+=.04
    a=solve(rig,p,L,root,tmp_path/'a');p.observations[1].uv=(900.,-300.)
    b=solve(rig,p,L,root,tmp_path/'b')
    aa=np.load(a['motion']);bb=np.load(b['motion'])
    np.testing.assert_array_equal(aa['position'],bb['position'])
    np.testing.assert_array_equal(aa['local'][:,1:],L[:,1:])
    np.testing.assert_allclose(np.linalg.det(aa['R']),1,atol=1e-10)
    rest=np.linalg.norm(rig.heads[1:]-rig.heads[rig.parents[1:]],axis=-1)
    lengths=np.linalg.norm(aa['position'][:,1:]-aa['position'][:,rig.parents[1:]],axis=-1)
    np.testing.assert_allclose(lengths,np.repeat(rest[None],12,axis=0),atol=1e-10)
    assert np.isfinite(aa['position']).all()


def test_skeleton_review_projects_time_joint_arrays_as_points(tmp_path,monkeypatch):
    cv2=pytest.importorskip('cv2')
    from animagic.contact_recovery import skeleton_review
    from animagic.config import Settings
    import subprocess
    p=profile(tmp_path);rig=clean_rig();motion=tmp_path/'motion.npz'
    np.savez(motion,position=np.repeat(rig.heads[None],12,axis=0),fps=24)
    class Capture:
        def get(self,*a):return 24
        def set(self,*a):return True
        def read(self):return True,np.full((64,96,3),230,np.uint8)
        def release(self):pass
    monkeypatch.setattr(cv2,'VideoCapture',lambda *a:Capture())
    calls=[];monkeypatch.setattr(subprocess,'run',lambda cmd,**kw:calls.append(cmd))
    result=skeleton_review(Settings(_env_file=None),rig,motion,p,tmp_path)
    assert len(list((tmp_path/'skeleton_frames').glob('*.png')))==12
    assert len(calls)==2 and result['skeleton_preview'].endswith('skeleton.mp4')


def test_flat_support_rejects_a_tilted_patch_even_when_lowest_point_touches_floor(tmp_path):
    torch=pytest.importorskip('torch')
    from scipy.spatial.transform import Rotation
    p=profile(tmp_path);p.supports[0].flat=True;p.adam_steps=0;p.lbfgs_steps=0
    rig=clean_rig();L=np.tile(np.eye(3),(12,3,1,1));L[:,1]=Rotation.from_euler('x',70,degrees=True).as_matrix()
    root=np.tile(rig.heads[0],(12,1));m=Model(rig,p)
    with torch.no_grad():_,_,_,V=m.evaluate(torch.tensor(L),torch.tensor(root))
    root[:,2]-=V.numpy()[:,p.regions['sole'],2].min(1)
    result=solve(rig,p,L,root,tmp_path/'tilted')
    report=json.loads(open(result['diagnostics']).read())
    assert report['terms']['support']<1e-10
    assert report['terms']['support_flatness']>1
