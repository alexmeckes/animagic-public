from types import SimpleNamespace
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from experiments.salvage_body_posture import centroid_moments, body_regions, observables, posture_loss


def fixture():
    rng=np.random.default_rng(7)
    verts=rng.uniform(-.1,.1,(60,3));verts[:,2]=np.repeat([.33,.55,.75],20)
    weights=rng.uniform(size=(60,5));weights/=weights.sum(1,keepdims=True)
    rig=SimpleNamespace(arm_world=np.eye(4),verts_world=verts,verts_arm=verts,
                        heads=rng.uniform(-.05,.05,(5,3)),weights=weights)
    offsets,masses=map(torch.tensor,centroid_moments(rig))
    D=torch.tensor(Rotation.random(15,random_state=rng).as_matrix().reshape(3,5,3,3))
    P=torch.tensor(rig.heads[None]+rng.uniform(-.05,.05,(3,5,3)))
    return rig,D,P,offsets,masses


def test_surface_centroids_match_independent_full_skinning():
    rig,D,P,offsets,masses=fixture()
    centers=observables(D,P,0,list(range(5)),offsets,masses)[-1].numpy()
    vertices=np.einsum('vb,tbij,vbj->tvi',rig.weights,D.numpy(),rig.verts_arm[:,None]-rig.heads[None])
    vertices+=np.einsum('vb,tbj->tvj',rig.weights,P.numpy())
    expected=np.stack([vertices[:,ids].mean(1) for ids in body_regions(rig)],axis=1)
    np.testing.assert_allclose(centers,expected,atol=1e-12)


def test_posture_is_invariant_to_camera_heading_and_world_translation():
    _,D,P,offsets,masses=fixture()
    yaw=torch.tensor(Rotation.from_euler('z',67,degrees=True).as_matrix())
    before=observables(D,P,0,list(range(5)),offsets,masses)
    after=observables(yaw@D,P@yaw.T+torch.tensor([5.,7.,2.]),0,list(range(5)),offsets,masses)
    for a,b in zip(before[:4],after[:4]):torch.testing.assert_close(a,b)


def test_upright_chest_cannot_hide_tilted_lower_body():
    D=torch.eye(3,dtype=torch.float64).repeat(8,5,1,1)
    P=torch.zeros((8,5,3),dtype=torch.float64);P[:,:,2]=torch.arange(5)*.15
    offsets=torch.zeros((3,5,3),dtype=torch.float64)
    masses=torch.zeros((3,5),dtype=torch.float64);masses[0,0]=masses[1,3]=masses[2,4]=1
    good=posture_loss(observables(D,P,0,list(range(5)),offsets,masses))
    D[:,:3]=torch.tensor(Rotation.from_euler('y',12,degrees=True).as_matrix())
    D.requires_grad_();values=observables(D,P,0,list(range(5)),offsets,masses)
    assert values[0][:,3].abs().max()==0
    loss=posture_loss(values);assert loss>good+.1
    loss.backward();assert torch.isfinite(D.grad).all() and D.grad[:,:3].abs().sum()>0
