"""Check exact zero initialization, bounded parameter scope and flow sign/mask."""
import torch
from temporal_predictor_adapter import LowRankLinear, flow_example, flow_loss
torch.manual_seed(381)
b=torch.nn.Linear(12,6);m=LowRankLinear(b,rank=3);x=torch.randn(2,12)
assert torch.equal(m(x),b(x))
y=torch.randn(2,6);opt=torch.optim.AdamW([m.down,m.up],lr=.01)
old=b.weight.detach().clone();loss=(m(x)-y).square().mean();loss.backward()
assert m.up.grad.norm()>0 and b.weight.grad is None
opt.step();assert torch.equal(old,b.weight)
m.enabled=False;assert torch.equal(m(x),b(x))
clean=torch.randn(1,4,5,6);noise=torch.randn_like(clean);mask=torch.tensor([[1.,0,0,0]])
noisy,v=flow_example(clean,noise,.7,mask)
assert torch.equal(noisy[:,0],clean[:,0])
assert torch.allclose((noisy+.7*v)[:,1:],clean[:,1:],atol=1e-6)
bad=v.clone();bad[:,0]+=1000;assert flow_loss(bad,v,mask)==0
print('Adapter identity, frozen base, gradient, flow direction and masking checks passed.')
