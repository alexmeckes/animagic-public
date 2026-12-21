"""Print deterministic PyTorch3D/shim FPS results for cross-runtime comparison."""

from __future__ import annotations

import json
import hashlib
import inspect
from pathlib import Path

import numpy as np
import torch
from pytorch3d.ops import sample_farthest_points
from pytorch3d.ops.utils import masked_gather


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(20260922)
    tests = []
    for count, samples, batch in ((32, 12, 2), (256, 64, 2), (8192, 2048, 1)):
        points = torch.from_numpy(rng.normal(size=(batch, count, 3)).astype(np.float32)).to(device)
        for random_start in (False, True):
            torch.manual_seed(2026)
            selected, indices = sample_farthest_points(points, K=samples, random_start_point=random_start)
            torch.cuda.synchronize() if device == "cuda" else None
            gather = masked_gather(points, indices)
            host_indices = indices.cpu().contiguous().numpy()
            tests.append({"n": count, "k": samples, "b": batch, "r": random_start,
                          "first": host_indices[:, 0].tolist(),
                          "sha": hashlib.sha256(host_indices.tobytes()).hexdigest(),
                          "g": float((selected - gather).abs().max())})
    points = torch.tensor([[[1., 2.], [3., 4.], [5., 6.]]], device=device)
    padded = masked_gather(points, torch.tensor([[2, -1, 0]], device=device))
    assert padded.cpu().tolist() == [[[5., 6.], [0., 0.], [1., 2.]]]
    implementation = Path(inspect.getsourcefile(sample_farthest_points))
    print("ANIMAGIC_SAMPLER_RESULT_JSON=" + json.dumps({"backend": sample_farthest_points.__module__,
                      "source_sha": hashlib.sha256(implementation.read_bytes()).hexdigest(),
                      "torch": torch.__version__, "tests": tests}, separators=(",", ":")))


if __name__ == "__main__":
    main()
