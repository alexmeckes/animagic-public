"""Isolated ActionMesh experiment compatibility package; not PyTorch3D proper.

Only the two point-cloud operations used by the supplied-mesh VAE are present.
This package is injected via PYTHONPATH for one A/B run; it is never installed
into a shared environment or used by the normal video-only pipeline.
"""
