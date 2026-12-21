"""Local finite-triangle overlap depth for the experimental arm contact solver.

The separating-axis depth is a corrective surrogate, not a replacement for the
independent full-mesh intersection gate. It does not detect enclosed volumes.
"""
import torch


def penetration_depth(a, b):
    """Piecewise differentiable minimum separation distance for paired triangles.

    a,b: (...,3,3). Test triangle normals, edge cross products and in-plane
    edge normals. The latter handle coplanar pairs. A shared, zero-width axis
    carries no separation information for a coplanar pair and is ignored.
    Degenerate all-point/line pairs return zero; the independent oracle remains
    authoritative, so an unhandled overlap cannot pass acceptance.
    """
    ea = torch.roll(a, -1, dims=-2) - a
    eb = torch.roll(b, -1, dims=-2) - b
    na = torch.linalg.cross(ea[..., 0, :], ea[..., 1, :])
    nb = torch.linalg.cross(eb[..., 0, :], eb[..., 1, :])
    cross = torch.linalg.cross(ea[..., :, None, :], eb[..., None, :, :]).flatten(-3, -2)
    axes = torch.cat([na[..., None, :], nb[..., None, :], cross,
                      torch.linalg.cross(na[..., None, :].expand_as(ea), ea),
                      torch.linalg.cross(nb[..., None, :].expand_as(eb), eb)], dim=-2)
    lengths = torch.linalg.vector_norm(axes, dim=-1)
    unit = axes / lengths.clamp_min(1e-15)[..., None]
    pa = torch.einsum('...vc,...kc->...kv', a, unit)
    pb = torch.einsum('...vc,...kc->...kv', b, unit)
    amin, amax = pa.amin(-1), pa.amax(-1)
    bmin, bmax = pb.amin(-1), pb.amax(-1)
    depth = torch.minimum(amax-bmin, bmax-amin)
    flat_shared = ((amax-amin).abs()<1e-12) & ((bmax-bmin).abs()<1e-12) & ((amin-bmin).abs()<1e-12)
    valid = (lengths>1e-14) & ~flat_shared
    depth = torch.where(valid, depth, torch.full_like(depth, float('inf'))).amin(-1)
    return torch.where(torch.isfinite(depth), depth.clamp_min(0), torch.zeros_like(depth))
