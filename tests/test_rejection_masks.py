from pathlib import Path

import numpy as np
import pytest

from animagic.stages.track import load_tracks, merge


def test_merge_preserves_rejections_and_legacy_unknowns():
    def part(ids, mask=None):
        p={'tracks':np.zeros((3,len(ids),2)), 'visibility':np.zeros((3,len(ids))),
           'vert_idx':np.array(ids),'t0':np.zeros(len(ids),int)}
        if mask is not None: p['observation_mask']=mask
        return p
    mask=np.ones((3,2),bool);mask[1,0]=False
    merged=merge([part([0,1],mask),part([2])])
    np.testing.assert_array_equal(merged['observation_mask'][:,:2],mask)
    assert merged['observation_mask'][:,2].all()  # occluded does not mean explicitly rejected


def legacy(tmp_path):
    raw=np.arange(16,dtype=float).reshape(4,2,2)+10
    confidence=np.ones((4,2));confidence[1,1]=0
    filtered=confidence.copy();filtered[2,0]=0
    (tmp_path/'r0').mkdir()
    np.savez(tmp_path/'r0/tracks.npz',tracks=raw,visibility=confidence)
    np.savez(tmp_path/'queries_r0.npz',vert_idx=[5,7])
    path=tmp_path/'tracks.npz'
    np.savez(path,tracks=(raw/[2,3]).astype(np.float32),visibility=filtered,vert_idx=[5,7])
    return path,raw


def test_legacy_mask_recovery_distinguishes_filter_rejection_from_occlusion(tmp_path):
    path,_=legacy(tmp_path);original=path.read_bytes()
    result=load_tracks(path)
    assert result['mask_provenance']=='recovered_from_matching_raw_rounds'
    assert result['observation_mask'][1,1]  # originally occluded: keep soft confidence policy
    assert not result['observation_mask'][2,0]  # originally visible, then rejected
    assert path.read_bytes()==original


def test_cannot_recover_from_stale_round_coordinates_or_different_query_order(tmp_path):
    path,raw=legacy(tmp_path)
    raw[2,0,0]+=8
    np.savez(tmp_path/'r0/tracks.npz',tracks=raw,visibility=np.ones((4,2)))
    assert 'observation_mask' not in load_tracks(path)
    np.savez(tmp_path/'queries_r0.npz',vert_idx=[7,5])
    assert 'observation_mask' not in load_tracks(path)


def test_existing_mask_checked_and_reused_without_raw_files(tmp_path):
    path=tmp_path/'tracks.npz';mask=np.ones((4,2),bool);mask[3,1]=False
    np.savez(path,visibility=np.ones((4,2)),observation_mask=mask)
    np.testing.assert_array_equal(load_tracks(path)['observation_mask'],mask)
    np.savez(path,visibility=np.ones((4,2)),observation_mask=np.ones((2,4)))
    with pytest.raises(ValueError,match='mask shape'):load_tracks(path)


def test_provisional_solver_cannot_fit_explicitly_rejected_points(tmp_path):
    from test_ik import two_bone_rig, side_camera
    from animagic.stages.ik import solve_ik
    rig,cam=two_bone_rig(n=100),side_camera()
    tracks=np.repeat(cam.project(rig.verts_world)[None],6,axis=0)
    mask=np.ones((6,100),bool);mask[1:5,:30]=False
    corrupted=tracks.copy();corrupted[~mask]+=[200,-120]
    def solve(points,name):
        return solve_ik(rig,cam,np.arange(100),points,mask.astype(float),24,tmp_path/f'{name}.bvh',
                        iters=40,vis_floor=.3,observation_mask=mask)
    a,b=solve(tracks,'clean'),solve(corrupted,'corrupted')
    np.testing.assert_allclose(a.R_world,b.R_world,atol=1e-12)
    np.testing.assert_allclose(a.t_root,b.t_root,atol=1e-12)
