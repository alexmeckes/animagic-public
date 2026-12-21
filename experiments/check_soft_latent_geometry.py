"""Meaningful controls: rigid invariance, nonzero damage gradients and trust cap."""
import torch
from soft_latent_geometry import geometry_terms,surface_loss,project_relative_rms_
v=torch.tensor([[0.,0,0],[1.,0,0],[0.,1,0]],dtype=torch.float64)
f=torch.tensor([[0,1,2]])
l=torch.tensor([[1.,2**.5,1.]],dtype=torch.float64)
a=torch.tensor([.5],dtype=torch.float64)
r=torch.tensor([[0.,-1,0],[1.,0,0],[0,0,1.]],dtype=torch.float64)
assert all(float(x)==0 for x in geometry_terms(v@r+3,f,l,a))
x=(v*3).requires_grad_();s,c=geometry_terms(x,f,l,a);s.backward()
assert float(s.detach())>0 and torch.isfinite(x.grad).all() and float(x.grad.norm())>0
x=(v*.1).requires_grad_();s,c=geometry_terms(x,f,l,a);c.backward()
assert float(c.detach())>0 and torch.isfinite(x.grad).all() and float(x.grad.norm())>0
x=(v+torch.tensor([.1,0,0])).requires_grad_();loss=surface_loss(x,v,1);loss.backward()
assert loss>0 and torch.isfinite(x.grad).all() and x.grad.norm()>0
d=torch.ones(4,16,4);project_relative_rms_(d,.05)
assert torch.allclose(d.square().mean((-2,-1)).sqrt(),torch.full((4,),.05))
print('PASS: rigid geometry invariance, damage/surface gradients, per-frame RMS projection')
