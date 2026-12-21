import copy
import numpy as np
import pytest
cv2=pytest.importorskip('cv2')

from animagic.hand_reacquisition import affine_paths,merge_reacquisitions
from animagic.video_observations import Preparation


def fixture(occluded=(),last_seed=False):
    frames=np.full((15,128,128,3),240,np.uint8)
    rng=np.random.default_rng(9)
    patch=rng.integers(10,240,(21,21,3),dtype=np.uint8);patch[:,:,2]=220
    for f in range(15):
        if f in occluded:continue
        tile=np.full((41,41,3),240,np.uint8);tile[10:31,10:31]=patch
        M=cv2.getRotationMatrix2D((20,20),f*5,1)
        tile=cv2.warpAffine(tile,M,(41,41),borderValue=(240,240,240))
        frames[f,40:81,20+f:61+f]=tile
    seeds=[dict(frame=0,point='hand',uv=[40,60],sigma_px=4,split='fit',evidence='Known synthetic hand patch')]
    if last_seed:seeds.append(dict(frame=14,point='hand',uv=[54,60],sigma_px=4,split='fit',evidence='Known reappearance identity'))
    config=Preparation(video={'path':'none','sha256':'0'*64},frames=15,fps=12,native_resolution=[128,128],seeds=seeds,assumptions=['Known rigid rotating patch'])
    return frames,config


def test_rotating_translating_patch_preserves_center():
    frames,c=fixture();paths,stops=affine_paths(frames,c,np.ones(2),['hand'])
    assert all((f,'hand') in paths for f in range(1,11)),stops
    for (f,_),rows in paths.items():
        for r in rows:np.testing.assert_allclose(r['uv'],[40+f,60],atol=1.)


def test_occlusion_remains_gap_but_later_seed_recovers_reappearance():
    frames,c=fixture(occluded=[6,7,8],last_seed=True)
    paths,stops=affine_paths(frames,c,np.ones(2),['hand'])
    assert all((f,'hand') not in paths for f in [6,7,8])
    assert (10,'hand') in paths and any(r['seed_frame']==14 for r in paths[(10,'hand')])
    assert stops


def rows():
    return [dict(id=f'{p}:4',point=p,frame=4,state='gap',uv=None,reason='no_surviving_track',reserved=True,review='pending') for p in ['left','right']]


def candidate(x,seed=0):return dict(uv=[x,20],seed_frame=seed,features=8,correlation=.8,sigma_px=4)


def test_other_hand_collision_rejected_and_reserved_metadata_kept():
    base=rows();base[1].update(state='proposed',uv=[30,20],reason='flow_consistent')
    before=copy.deepcopy(base)
    result=merge_reacquisitions(base,{(4,'left'):[candidate(31)]},['left','right'],12)
    assert result[0]['state']=='gap' and result[0]['reacquisition_rejection']=='other_hand_ambiguous'
    assert result[0]['reserved'] and result[1]==base[1] and base==before


def test_two_new_hands_cannot_claim_same_feature():
    result=merge_reacquisitions(rows(),{(4,'left'):[candidate(30)],(4,'right'):[candidate(31)]},['left','right'],12)
    assert all(r['state']=='gap' for r in result)


def test_independent_seed_disagreement_is_not_averaged():
    result=merge_reacquisitions(rows(),{(4,'left'):[candidate(30),candidate(55,8)]},['left','right'],12)
    assert result[0]['state']=='gap' and result[0]['reacquisition_rejection']=='independent_paths_disagree'


def test_existing_points_untouched_and_new_points_remain_unreviewed():
    base=rows();base[1].update(state='seed',uv=[90,20]);original=copy.deepcopy(base)
    result=merge_reacquisitions(base,{(4,'left'):[candidate(30)],(4,'right'):[candidate(50)]},['left','right'],12)
    assert result[1]==original[1] and result[0]['review']=='pending' and result[0]['state']=='proposed'
    assert base==original
