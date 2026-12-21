"""Arm orientation frames for the constrained biped experiment."""
import torch


def shoulder_frame(direction):
    """Segment direction and its forward bend plane (direction must not face forward)."""
    length = direction.norm(dim=-1, keepdim=True)
    if not torch.isfinite(direction).all() or (length < 1e-8).any():
        raise ValueError('Shoulder direction must be finite and nonzero')
    x = direction / length
    forward = torch.tensor([0., -1., 0.], dtype=x.dtype, device=x.device).expand_as(x)
    y = forward - (forward*x).sum(-1, keepdim=True)*x
    plane_length = y.norm(dim=-1, keepdim=True)
    if (plane_length < 1e-8).any():
        raise ValueError('Direction is parallel to forward; transport an existing hinge frame instead')
    y = y / plane_length
    return torch.stack([x, y, torch.cross(x, y, dim=-1)], dim=-1)


def bend_frame(frame, angle):
    """Carry elbow roll through its hinge, including a forward-pointing forearm.

    Rebuilding a frame from forearm direction and a fixed forward reference
    loses its roll when the two become parallel. Transport the shoulder frame
    around its existing hinge instead.
    """
    c, s = torch.cos(angle)[:, None], torch.sin(angle)[:, None]
    x, y, z = frame[:, :, 0], frame[:, :, 1], frame[:, :, 2]
    return torch.stack([x*c+y*s, -x*s+y*c, z], dim=-1)
