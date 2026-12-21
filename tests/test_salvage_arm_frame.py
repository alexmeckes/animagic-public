"""Regression for the forward-pointing elbow orientation singularity."""
import numpy as np
import pytest
import torch

from animagic.arm_pose import shoulder_frame as basis, bend_frame


def test_forward_forearm_retains_valid_orientation_and_derivatives():
    shoulder=basis(torch.tensor([[1.,0.,0.]],dtype=torch.float64))
    angles=torch.tensor([0.,np.pi/2-1e-7,np.pi/2,np.pi/2+1e-7,np.pi],dtype=torch.float64,requires_grad=True)
    frames=bend_frame(shoulder.expand(5,3,3),angles)
    assert torch.allclose(frames.transpose(1,2)@frames,torch.eye(3,dtype=torch.float64).expand(5,3,3),atol=1e-12)
    assert torch.allclose(torch.linalg.det(frames),torch.ones(5,dtype=torch.float64),atol=1e-12)
    assert torch.allclose(frames[2,:,0],torch.tensor([0.,-1.,0.],dtype=torch.float64),atol=1e-12)
    assert (frames[3]-frames[1]).abs().max()<3e-7
    derivative=torch.autograd.grad(frames[:,:,0].sum(),angles)[0]
    assert torch.isfinite(derivative).all()


@pytest.mark.parametrize('direction', [[0.,0.,0.],[0.,-1.,0.],[0.,1.,0.]])
def test_ambiguous_reference_cannot_silently_make_a_degenerate_frame(direction):
    with pytest.raises(ValueError):
        basis(torch.tensor([direction],dtype=torch.float64))
