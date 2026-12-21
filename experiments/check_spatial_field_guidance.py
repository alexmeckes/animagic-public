import torch
from spatial_field_guidance import field_divergence,project_delta_
teacher=torch.tensor([-10.,-1.,0.,1.,10.])
x=teacher.clone().requires_grad_();loss=field_divergence(x,teacher);loss.backward()
assert abs(float(loss.detach()))<1e-7 and x.grad.abs().max()<1e-7
x=(-teacher).requires_grad_();loss=field_divergence(x,teacher);loss.backward()
assert torch.isfinite(x.grad).all() and x.grad.norm()>0
with torch.no_grad():after=field_divergence(x-.1*x.grad,teacher)
assert after<loss.detach()
d=torch.ones(4,16,8);project_delta_(d,.1)
assert torch.allclose(d.square().mean((-2,-1)).sqrt(),torch.full((4,),.1))
print('PASS: field self-agreement, finite corrective gradient, descent direction, per-frame trust bound')
