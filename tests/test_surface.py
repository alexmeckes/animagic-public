import numpy as np
import pytest

from animagic.surface import infer_attachments, continuity_report, surface_weights


def split_quad(gap=0.):
    return np.array([[0.,0,0],[1,0,0],[0,1,0], [1+gap,0,0],[1,1,0],[gap,1,0]]), np.array([[0,1,2],[3,4,5]])


def test_edge_supported_near_seam_is_detected_without_changing_render_points():
    v,f = split_quad(1e-5); original=v.copy()
    a = infer_attachments(v,f)
    assert a['mapping'][1] == a['mapping'][3]
    assert a['mapping'][2] == a['mapping'][5]
    np.testing.assert_array_equal(v,original)
    sv,sf,w = surface_weights(v,f,np.ones((6,1)),a)
    assert len(sv)==4 and np.all(w==1)


def test_large_gap_and_separate_objects_are_not_welded():
    v,f=split_quad(.02)
    assert not infer_attachments(v,f)['groups']
    v,f=split_quad()
    objects=[{'v_offset':0,'v_count':3},{'v_offset':3,'v_count':3}]
    a=infer_attachments(v,f,objects)
    assert not a['groups'] and not a['ambiguous']


def test_opposed_shells_not_welded_and_point_contacts_request_review_only():
    v=np.array([[0.,0,0],[1,0,0],[0,1,0]]*2);f=np.array([[0,1,2],[5,4,3]])
    a=infer_attachments(v,f)
    assert not a['groups'] and len(a['ambiguous'])==3
    motion=np.repeat(v[None],4,axis=0);motion[2,3:,2]+=.1
    q=continuity_report(v,motion,a)
    assert not q['passed'] and q['ambiguous']['failed_frames']==[2]


def test_tear_detected_even_when_each_triangle_stays_rigid():
    v,f=split_quad();a=infer_attachments(v,f)
    motion=np.repeat(v[None],4,axis=0);motion[2,3:,2]+=.1
    q=continuity_report(v,motion,a)
    assert not q['passed'] and q['intended']['failed_frames']==[2]
    # A whole-model translation preserves attachments.
    motion=np.repeat(v[None],4,axis=0)+np.arange(4)[:,None,None]
    assert continuity_report(v,motion,a)['passed']


def test_scale_and_roundoff_do_not_hide_coincident_contacts():
    v=np.array([[0.,0,0],[1,0,0],[0,1,0], [1e-8,0,0],[-1,0,0],[0,-1,0]])
    f=np.array([[0,1,2],[3,4,5]])
    motion=np.repeat(v[None],4,axis=0);motion[1,3:,2]+=.1
    a=infer_attachments(v,f);q=continuity_report(v,motion,a)
    b=infer_attachments(v*100,f);qq=continuity_report(v*100,motion*100,b)
    assert not a['groups'] and len(a['ambiguous'])==1
    assert not q['passed']
    assert q['ambiguous']['peak_growth_pct_diag']==pytest.approx(qq['ambiguous']['peak_growth_pct_diag'])


def test_reference_bind_preserves_existing_coupling_but_not_independent_parts():
    v=np.array([[0.,0,0],[1,0,0],[0,1,0], [0,0,0],[-1,0,0],[0,-1,0]])
    f=np.array([[0,1,2],[3,4,5]])
    independent=np.zeros((6,2));independent[:3,0]=1;independent[3:,1]=1
    a=infer_attachments(v,f,bind_weights=independent)
    assert not a['groups']
    coupled=np.zeros((6,2));coupled[:,0]=1
    b=infer_attachments(v,f,bind_weights=coupled)
    assert b['mapping'][0]==b['mapping'][3]
    assert b['report']['preserved_reference_bind_groups']==1
