"""Masked point gather semantics matching PyTorch3D's public helper.

Reference: https://github.com/facebookresearch/pytorch3d/blob/main/pytorch3d/ops/utils.py
"""

from __future__ import annotations

import torch


def masked_gather(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    if points.ndim != 3 or idx.shape[0] != points.shape[0]:
        raise ValueError("points and idx must share a batch dimension")
    channels = points.shape[-1]
    if idx.ndim == 2:
        expanded = idx[..., None].expand(-1, -1, channels)
        source = points
    elif idx.ndim == 3:
        expanded = idx[..., None].expand(-1, -1, -1, channels)
        source = points[:, :, None, :].expand(-1, -1, idx.shape[2], -1)
    else:
        raise ValueError("idx must have rank 2 or 3")
    missing = expanded == -1
    selected = source.gather(1, expanded.clamp_min(0))
    return selected.masked_fill(missing, 0.0)
