import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from animagic.game_cycle import choose_cycle


def test_complete_cycle_not_opposite_foot_half_cycle():
    t=np.arange(100);r=np.tile(np.eye(3),(100,22,1,1));p=np.zeros((100,22,3))
    for j,phase in [(1,0),(5,np.pi)]:
        r[:,j]=Rotation.from_rotvec(np.stack([.4*np.sin(t*2*np.pi/30+phase),np.zeros(100),np.zeros(100)],-1)).as_matrix()
    result=choose_cycle(r,p,1,10,(14,40))
    assert result['length']==30
    assert result['original_boundary_rotation_max_deg']<1e-10


def test_static_hold_is_not_a_walk_cycle():
    with pytest.raises(ValueError,match='non-static'):
        choose_cycle(np.tile(np.eye(3),(100,22,1,1)),np.zeros((100,22,3)),1,10,(20,35))
