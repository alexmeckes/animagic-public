"""Whole-body posture observables for the Salvage diagnostic, in Z-up space."""
import numpy as np
import torch

CORE = ['Hip', 'Waist', 'Spine01', 'Spine02', 'Head']
BANDS = [(0.28, 0.38), (0.50, 0.61), (0.68, 0.90)]


def body_regions(rig):
    """Frozen rest-space regions, independent of the candidate pose."""
    return [np.flatnonzero((rig.verts_world[:, 2] > a) & (rig.verts_world[:, 2] < b) &
                          (abs(rig.verts_world[:, 0]) < .20)) for a, b in BANDS]


def centroid_moments(rig):
    assert np.allclose(rig.arm_world, np.eye(4), atol=1e-8)
    offsets = []; masses = []
    for ids in body_regions(rig):
        if len(ids) < 10: raise ValueError('Missing torso/head review region')
        weights = rig.weights[ids]
        offsets.append(np.einsum('vb,vbj->bj', weights,
                       rig.verts_arm[ids, None]-rig.heads[None])/len(ids))
        masses.append(weights.mean(0))
    return np.array(offsets), np.array(masses)


def observables(D, P, hip_id, core_ids, offsets, masses):
    forward = -D[:, hip_id, :, 1]
    forward = torch.cat([forward[:, :2], forward[:, :1]*0], -1)
    forward = forward / torch.linalg.vector_norm(forward, dim=1, keepdim=True).clamp_min(1e-8)
    right = torch.stack([-forward[:, 1], forward[:, 0], forward[:, 0]*0], -1)
    up = D[:, core_ids, :, 2]
    lateral = torch.atan2((up*right[:, None]).sum(-1), up[:, :, 2])
    pitch = torch.atan2((up*forward[:, None]).sum(-1), up[:, :, 2])
    centers = torch.einsum('tbij,rbj->tri', D, offsets) + torch.einsum('rb,tbj->trj', masses, P)
    axes = centers[:, 1:]-centers[:, :1]
    surface_lateral = torch.atan2((axes*right[:, None]).sum(-1), axes[:, :, 2])
    segment_forward = -D[:, core_ids, :, 1]
    twist = torch.atan2((segment_forward*right[:, None]).sum(-1),
                        (segment_forward*forward[:, None]).sum(-1))
    return lateral, surface_lateral, pitch, twist, centers


def posture_loss(values):
    lateral, surface, pitch, twist, _ = values
    # Soft limits permit alternating sway; persistent per-segment bias costs extra.
    loss = 120*torch.relu(lateral.abs()-np.deg2rad(4)).square().mean()
    loss += 30*lateral.mean(0).square().mean()
    loss += 160*torch.relu(surface.abs()-np.deg2rad(3)).square().mean()
    loss += 35*surface.mean(0).square().mean()
    loss += 2*torch.relu(twist.abs()-np.deg2rad(15)).square().mean()
    loss += 10*(torch.relu(pitch-np.deg2rad(25)).square() +
                torch.relu(-pitch-np.deg2rad(5)).square()).mean()
    return loss
