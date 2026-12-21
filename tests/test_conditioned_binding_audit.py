import numpy as np
import pytest
from experiments.conditioned_binding_audit import corner_rows, audit_joints


def test_original_corner_identity_is_kept_across_export_permutation():
    v=np.array([[0.,0,0],[1,0,0],[1,1,0],[0,0,0],[1,1,0],[0,1,0]])
    f=np.array([[0,1,2],[3,4,5]]);order=np.arange(5,-1,-1)
    m,r=corner_rows(v,f,v[order],np.argsort(order)[f],1e-6)
    np.testing.assert_array_equal(m,order)
    assert r['triangle_bijection']
    with pytest.raises(ValueError,match='Merged'):
        corner_rows(v,f,v[[0,1,2,5]],np.array([[0,1,2],[0,2,3]]),1e-6)


def test_joint_check_allows_declared_removed_root_but_detects_shift_or_reparent():
    names=['Root','Hip','Knee'];heads=np.array([[0.,0,0],[0,0,1],[1,0,0]])
    cols,r=audit_joints(names,heads,[-1,0,1],['Hip','Knee'],heads[1:],[-1,0],tolerance=1e-6)
    assert cols.tolist()==[1,2] and r['removed_names']==['Root']
    with pytest.raises(ValueError,match='positions'):
        audit_joints(names,heads,[-1,0,1],['Hip','Knee'],heads[1:]+.01,[-1,0],tolerance=1e-6)
    with pytest.raises(ValueError,match='hierarchy'):
        audit_joints(names,heads,[-1,0,1],['Hip','Knee'],heads[1:],[-1,-1],tolerance=1e-6)
