"""Pure-Torch farthest-point sampling for the bounded ActionMesh mesh-input A/B.

Implements the mathematical greedy FPS operation of PyTorch3D's
sample_farthest_points for fixed-size point clouds. It is substantially slower
than the CUDA kernel and may differ at floating-point ties. The exact A/B input
uses K=int, lengths=None, float16/float32 CUDA point clouds.
Reference: https://github.com/facebookresearch/pytorch3d/blob/stable/pytorch3d/ops/sample_farthest_points.py
"""

from __future__ import annotations

import torch

from .utils import masked_gather


def sample_farthest_points(points: torch.Tensor, lengths=None, K: int = 50, random_start_point: bool = False):
    if points.ndim != 3 or lengths is not None or not isinstance(K, int):
        raise NotImplementedError("Compatibility shim supports only fixed-size (B,N,D), lengths=None, K=int")
    batch, count, _ = points.shape
    if count == 0 or K < 1:
        raise ValueError("FPS needs a nonempty point cloud and positive K")
    data = points.to(torch.float32)
    lengths = torch.full((batch,), count, dtype=torch.int64, device=points.device)
    starts = torch.zeros_like(lengths)
    if random_start_point:
        # The cached PyTorch3D `stable` build draws one start per cloud on CPU,
        # unlike current `main`, which draws starts on the points device.
        for b in range(batch):
            starts[b] = torch.randint(high=lengths[b], size=(1,)).item()
    indices = torch.full((batch, K), -1, dtype=torch.int64, device=points.device)
    with torch.no_grad():
        for b in range(batch):
            nearest = torch.full((count,), float("inf"), dtype=torch.float32, device=points.device)
            chosen = starts[b]
            for i in range(min(count, K)):
                indices[b, i] = chosen
                delta = data[b] - data[b, chosen]
                nearest = torch.minimum(nearest, torch.square(delta).sum(dim=-1))
                chosen = torch.argmax(nearest)
    return masked_gather(data, indices), indices


__all__ = ["sample_farthest_points", "masked_gather"]
