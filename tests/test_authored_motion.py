"""Known motion, observation isolation and export controls for the local recipe path."""
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from animagic import bvh
from animagic.authored_motion import (AuthoredMotion, Recipe, Point, align_vectors,
                                    fit_parameters, diagnostics, run_authored, digest)
from animagic.camera import PinholeCamera
from animagic.rig import RigData
from animagic.stages.fit import build_bvh


def fixture():
    # Deliberately no Salvage names/indices. A single leg with blended surface
    # vertices catches lost axial roll which a joint-only test cannot detect.
    heads = np.array([[0,0,1.], [.2,0,.9], [.2,0,.5], [.2,0,.1]])
    verts = np.array([[.12,-.08,.8],[.28,.08,.8],[.28,-.08,.2],[.12,.08,.2]])
    weights = np.array([[.4,.6,0,0],[.3,.7,0,0],[0,0,.8,.2],[0,0,.5,.5]])
    rig = RigData(verts,verts.copy(),np.array([[0,1,2],[1,2,3]]),weights,heads,heads+[0,0,.1],
                  np.tile(np.eye(3),(4,1,1)),np.array([-1,0,1,2]),np.eye(4),
                  ['pelvis','leg','shin','boot'],[])
    data = dict(name='Synthetic crouch',rig=dict(path='rig.npz',sha256='0'*64),
        rigging_provenance='Known synthetic control',coordinates='identity-armature-z-up',
        frames=9,fps=24,parameters={'crouch':dict(low=.02,high=.2,default=.04)},
        channels={'zero':dict(kind='constant',values=[0]),'heading':dict(kind='constant',values=[0]),
                  'x':dict(kind='constant',values=[.3]),'y':dict(kind='constant',values=[-.2]),
                  'squat':dict(kind='pchip',times=[0,4,8],values=[0,{'terms':{'crouch':-1}},0])},
        heading='heading',root_offset=['x','y','squat'],root_heading_offset=['zero']*3,
        rotations={'pelvis':[]},chains=[dict(upper='leg',lower='shin',end='boot',pole=[0,-1,0],lift='zero')],
        anchors={'patch':[0,1]},prior_weight=0,reach_scale=.005,
        assumptions=['Known supported crouch, identity armature'],unknowns=['No visual acceptance'])
    recipe = Recipe.model_validate(data)
    return AuthoredMotion(recipe,rig),data


def test_actual_skin_follows_rigid_heading_with_translation_and_subframes():
    m,_ = fixture();t=np.arange(0,8.1,.5);base=m.generate([.12],t);origin=np.array([.3,-.2,0])
    for angle in (-45,90,180):
        Y=Rotation.from_euler('z',angle,degrees=True).as_matrix();z=m.generate([.12],t,extra_heading=angle)
        np.testing.assert_allclose(m.skin(z),(m.skin(base)-origin)@Y.T+origin,atol=1e-12)
        np.testing.assert_allclose(z['position'],(base['position']-origin)@Y.T+origin,atol=1e-12)
    # Support stays within the solver's 1e-6 reach margin, including straight-leg endpoints.
    np.testing.assert_allclose(base['position'][:,3],np.tile([.5,-.2,.1],(len(t),1)),atol=1.01e-6)


def test_antiparallel_and_degenerate_alignment():
    a=np.array([1.,2.,3.]);Q=align_vectors(a,-a)
    np.testing.assert_allclose(Q@a,-a,atol=1e-12)
    np.testing.assert_allclose(Q.T@Q,np.eye(3),atol=1e-12)
    assert np.linalg.det(Q)==pytest.approx(1.)
    with pytest.raises(ValueError,match='zero-length'):align_vectors([0,0,0],a)


def test_known_motion_recovery_never_reads_reserved_coordinates():
    m,_=fixture();camera=PinholeCamera(np.eye(3),np.array([0,0,-4]),500.,320,240,640,480)
    rows=[Point(frame=f,point='patch',uv=camera.project(m.generate([.14],[f])['points'][0])[0],
                sigma_px=1,split='fit',evidence='Exact synthetic surface center') for f in (2,4,6)]
    reserved=Point(frame=3,point='patch',uv=[0,0],sigma_px=.001,split='heldout',evidence='Excluded')
    a,_=fit_parameters(m,camera,rows+[reserved]);reserved.uv=(1e10,-1e10)
    b,_=fit_parameters(m,camera,rows+[reserved])
    np.testing.assert_array_equal(a,b)
    np.testing.assert_allclose(a,[.14],atol=1e-7)


def test_bvh_roundtrip_preserves_rotations_and_joint_positions(tmp_path):
    m,_=fixture();z=m.generate([.12]);p=tmp_path/'motion.bvh'
    bvh.write(build_bvh(m.rig,z['R'],z['t'],m.recipe.fps),p)
    motion=bvh.load(p);P,R=bvh.forward_kinematics(motion);ids=[motion.index(n) for n in m.rig.bone_names]
    np.testing.assert_allclose(P[:,ids],z['position'],atol=1e-7)
    np.testing.assert_allclose(R[:,ids],z['R'],atol=1e-7)
    assert motion.fps==pytest.approx(24,rel=1e-7)


@pytest.mark.parametrize('error',['future_channel','overlap','chain','anchor','bounds','coordinates','times'])
def test_bad_contract_fails_before_solving(error):
    m,d=fixture()
    if error=='future_channel':d['channels']['bad']={'kind':'sum','terms':{'not_here':1}}
    if error=='overlap':d['rotations']['leg']=[]
    if error=='chain':d['chains'][0]['lower']='pelvis'
    if error=='anchor':d['anchors']['patch']=[900]
    if error=='bounds':d['parameters']['crouch']['high']=.01
    if error=='coordinates':d['coordinates']='guess'
    if error=='times':d['channels']['squat']['times']=[0,9,8]
    with pytest.raises(ValueError):AuthoredMotion(Recipe.model_validate(d),m.rig)


def test_runner_is_local_pinned_non_overwriting_and_never_auto_approved(tmp_path,monkeypatch):
    from animagic import authored_motion as module
    from animagic import pipeline
    from typer.testing import CliRunner
    from animagic.cli import app
    m,d=fixture();rp=tmp_path/'rig.npz';rp.write_bytes(b'synthetic rig')
    d['rig']={'path':'rig.npz','sha256':digest(rp)};recipe=tmp_path/'recipe.json';recipe.write_text(json.dumps(d))
    monkeypatch.setattr(module,'load_rig',lambda _:m.rig)
    monkeypatch.setattr(pipeline,'get_backend',lambda *a:pytest.fail('remote backend initialized'))
    monkeypatch.setattr(pipeline,'get_provider',lambda *a:pytest.fail('provider initialized'))
    out=tmp_path/'out';result=CliRunner().invoke(app,['authored-motion',str(recipe),str(out)])
    assert result.exit_code==0,result.output
    summary=json.loads((out/'summary.json').read_text())
    assert summary['status']=='needs_review' and summary['export']=={}
    assert (out/'seed.npz').exists() and (out/'seed.bvh').exists()
    with pytest.raises(FileExistsError):run_authored(recipe,out)
    rp.write_bytes(b'changed')
    with pytest.raises(ValueError,match='Changed pinned'):run_authored(recipe,tmp_path/'bad')
    assert not (tmp_path/'bad').exists()
