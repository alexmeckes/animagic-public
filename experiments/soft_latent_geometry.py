"""Differentiable geometry terms for the bounded ActionMesh latent trial.

These are soft priors, not anatomy/contact validators. No model dependency.
"""
import math
import torch


def geometry_terms(vertices, faces, rest_lengths, rest_areas):
    tri=vertices[faces]
    lengths=torch.stack([(tri[:,1]-tri[:,0]).norm(dim=-1),
                         (tri[:,2]-tri[:,1]).norm(dim=-1),
                         (tri[:,0]-tri[:,2]).norm(dim=-1)],dim=-1)
    valid=rest_lengths>1e-6
    log_ratio=torch.log(lengths.clamp_min(1e-8)/rest_lengths.clamp_min(1e-8))
    stretch=torch.relu(log_ratio.abs()-math.log(2))[valid].square().mean()
    area=torch.linalg.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]).norm(dim=-1)/2
    collapse=torch.relu(.1-area/rest_areas.clamp_min(1e-10))[rest_areas>1e-10].square().mean()
    return stretch,collapse


def surface_loss(points,target,height):
    distance=torch.cdist(points.float(),target.float()).square()/(height**2)
    return .5*(distance.min(dim=1).values.mean()+distance.min(dim=0).values.mean())


def project_relative_rms_(delta,limit):
    with torch.no_grad():
        rms=delta.square().mean(dim=(-2,-1),keepdim=True).sqrt()
        delta.mul_((limit/rms.clamp_min(1e-12)).clamp_max(1))
