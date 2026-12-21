"""Opt-in low-rank updates inside the last two ActionMesh predictor blocks."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class LowRankLinear(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.down = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.down, a=math.sqrt(5))
        self.enabled = True

    def forward(self, x):
        y = self.base(x)
        return y + F.linear(F.linear(x, self.down), self.up).to(y.dtype) if self.enabled else y


def attach(model, rank=8):
    model.requires_grad_(False)
    names = []
    for index in [len(model.blocks)-2, len(model.blocks)-1]:
        for kind in ['s_attn', 'x_attn']:
            attn = getattr(model.blocks[index], kind)
            for name in ['to_q', 'to_v']:
                setattr(attn, name, LowRankLinear(getattr(attn, name), rank))
                names.append(f'blocks.{index}.{kind}.{name}')
    model.proj_out = LowRankLinear(model.proj_out, rank)
    names.append('proj_out')
    return names


def adapter_state(model):
    return {n: p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}


def enable(model, value):
    for m in model.modules():
        if isinstance(m, LowRankLinear): m.enabled = value


def flow_example(clean, noise, sigma, mask):
    """Additive sampler predicts clean minus noise while sigma decreases."""
    x = (1-sigma)*clean + sigma*noise
    x = torch.where(mask[..., None, None].bool(), clean, x)
    return x, clean-noise


def flow_loss(prediction, target, mask):
    per_frame = (prediction.float()-target.float()).square().mean((-1,-2))
    keep = 1-mask
    return (per_frame*keep).sum()/keep.sum()
