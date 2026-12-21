import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from test_rig_quality import clean_rig
from animagic.opening_pose import OpeningProfile,read_profile,recover,fk
from animagic.measurements import digest


def fixture(tmp_path):
    r=clean_rig();rigfile=tmp_path/'rig';rigfile.write_bytes(b'rig')
    source=tmp_path/'source';source.write_bytes(b'source');image=tmp_path/'reference.png';image.write_bytes(b'image')
    # Non-neutral, turned reference: never impose world-up identity implicitly.
    ref=np.repeat(Rotation.from_euler('z',35,degrees=True).as_matrix()[None],r.n_bones,0)
    rp=tmp_path/'reference.npz';np.savez(rp,R=ref,root=r.heads[0],bone_names=r.bone_names)
    def pin(p):return dict(path=str(p),sha256=digest(p))
    p=OpeningProfile(rig_sha256=digest(rigfile),source=pin(source),reference=pin(rp),reference_image=pin(image),
        fps=24,frames=24,hold_until=4,release_end=12,check_until=4,posture_bones=r.bone_names,
        orientation_limit_deg=8,assumptions=['Known short static opening; dynamic suffix must be untouched'])
    pf=tmp_path/'profile.json';pf.write_text(p.model_dump_json())
    return r,rigfile,ref,p,pf


def test_static_reference_preserved_and_wrong_opening_recovered_without_changing_later_action(tmp_path):
    r,rigfile,ref,p,pf=fixture(tmp_path)
    G=np.tile(ref,(24,1,1,1));root=np.tile(r.heads[0],(24,1))
    # Deliberate dynamic large rotations and root travel after release.
    G[12:,1]=Rotation.from_euler('y',np.linspace(0,110,12)[:,None],degrees=True).as_matrix()
    root[12:,0]+=np.linspace(0,.5,12)
    P=fk(r,G,root);m=tmp_path/'motion.npz';np.savez(m,R=G,position=P,fps=24)
    good=recover(r,rigfile,m,pf,tmp_path/'good');z=np.load(good['motion'])
    np.testing.assert_allclose(z['R'],G,atol=1e-14);np.testing.assert_allclose(z['position'],P,atol=1e-14)
    wrong=G.copy();wrong[:12]=Rotation.from_euler('x',32,degrees=True).as_matrix()@wrong[:12]
    wp=fk(r,wrong,root+np.array([.1,0,.1]));wp[12:]=P[12:]
    np.savez(m,R=wrong,position=wp,fps=24)
    fixed=recover(r,rigfile,m,pf,tmp_path/'fixed');z=np.load(fixed['motion']);q=json.loads(open(fixed['diagnostics']).read())
    assert not q['before']['passed'] and q['after']['passed']
    np.testing.assert_allclose(z['R'][:5],G[:5],atol=1e-14)
    np.testing.assert_array_equal(z['R'][12:],G[12:]);np.testing.assert_array_equal(z['position'][12:],P[12:])
    lengths=np.linalg.norm(z['position'][:,1:]-z['position'][:,r.parents[1:]],axis=-1)
    np.testing.assert_allclose(lengths,np.tile(np.linalg.norm(r.heads[1:]-r.heads[r.parents[1:]],axis=-1),(24,1)),atol=1e-12)


def test_changed_reference_and_invalid_rotation_are_rejected(tmp_path):
    r,rigfile,ref,p,pf=fixture(tmp_path)
    p.reference_image.path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):read_profile(pf,r,rigfile)
    p.reference_image.sha256=digest(p.reference_image.path)
    ref[0,0,0]=8;np.savez(p.reference.path,R=ref,root=r.heads[0],bone_names=r.bone_names)
    p.reference.sha256=digest(p.reference.path);pf.write_text(p.model_dump_json())
    with pytest.raises(ValueError,match='Invalid opening reference'):read_profile(pf,r,rigfile)


def test_failed_opening_gate_blocks_otherwise_accepted_workflow(tmp_path):
    from animagic.pipeline import _apply_workflow_summary
    from animagic.workflow import record_review,STAGES
    c=tmp_path/'concept';c.mkdir();rigfile=tmp_path/'rig';rigfile.write_bytes(b'rig');glb=c/'motion.glb';glb.write_bytes(b'motion')
    report=c/'opening.json';report.write_text(json.dumps({'passed':False}))
    (c/'manifest.json').write_text(json.dumps({'meta':{'opening_check':str(report)}}))
    summary=dict(candidate_export={'glb':str(glb)},export={'glb':str(glb)},quality={'status':'passed'},rig_qualification={'status':'passed'})
    _apply_workflow_summary(summary,c,rigfile)
    for stage in STAGES:record_review(c,stage,'accepted','test','Synthetic control')
    _apply_workflow_summary(summary,c,rigfile)
    assert summary['status']=='needs_review' and not summary['export']
    assert not summary['opening_pose_check']['passed']


def test_exported_mesh_gate_detects_wrong_opening_and_missing_interval(tmp_path,monkeypatch):
    from animagic import opening_quality
    r,rigfile,ref,p,pf=fixture(tmp_path)
    r.faces=np.vstack([r.faces,[0,6,12]])  # Include the fixture's otherwise isolated root vertex.
    monkeypatch.setattr(opening_quality,'load_rig',lambda path:r)
    P=fk(r,ref[None],r.heads[0][None])[0]
    cf=r.weights[:,:,None]*(r.verts_arm[:,None]-r.heads[None])
    v=np.einsum('jab,njb->na',ref,cf)+r.weights@P
    cache=tmp_path/'cache.npz';report=tmp_path/'check.json'
    frames=np.arange(1,6,dtype=float)
    def write(verts,frames):
        np.savez(cache,verts=verts,faces=r.faces,fps=24,up='z',sample_frames=frames)
    write(np.tile(v,(5,1,1)),frames)
    assert opening_quality.check_exported_opening(rigfile,pf,cache,report)['passed']
    wrong=np.tile(v,(5,1,1));wrong[2,:,0]+=.1
    write(wrong,frames)
    assert not opening_quality.check_exported_opening(rigfile,pf,cache,report)['passed']
    write(np.tile(v,(4,1,1)),frames[:4])
    assert not opening_quality.check_exported_opening(rigfile,pf,cache,report)['passed']


def test_earlier_limb_release_preserves_step_rotations_and_root_while_torso_is_still_anchored(tmp_path):
    from animagic.opening_pose import register
    r,_,ref,p,_=fixture(tmp_path)
    p.posture_bones=['root'];p.other_release_end=8
    G=np.tile(ref,(24,1,1,1));G[:,1]=Rotation.from_euler('x',25,degrees=True).as_matrix()@G[:,1]
    G[:,0]=Rotation.from_euler('y',20,degrees=True).as_matrix()@G[:,0]
    roots=np.tile(r.heads[0],(24,1));roots[:,0]+=np.linspace(0,.2,24)
    P=fk(r,G,roots);after,positions=register(r,p,G,P)
    np.testing.assert_allclose(after[8:,1:],G[8:,1:],atol=1e-14)
    np.testing.assert_allclose(positions[8:,0],P[8:,0],atol=1e-14)
    assert np.max(abs(after[8:12,0]-G[8:12,0]))>.01
