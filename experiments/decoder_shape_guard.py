"""Experimental rest-shape measurements and per-region anchor propagation gate.

A passed gate permits decoding only; it does not establish anatomy or motion fidelity.
"""
import numpy as np

class ShapeGuard:
    def __init__(self, rest, faces, regions, thresholds):
        self.rest = np.asarray(rest, dtype=float)
        self.faces = np.asarray(faces)
        self.edges = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
        self.lengths = np.linalg.norm(self.rest[self.edges[:, 0]] - self.rest[self.edges[:, 1]], axis=1)
        self.areas = self.area(self.rest)
        self.regions = {k: (m[self.edges].all(1) & (self.lengths > 1e-6), m[faces].all(1) & (self.areas > 1e-10)) for k, m in regions.items()}
        self.thresholds = thresholds

    def area(self, vertices):
        f = self.faces
        return np.linalg.norm(np.cross(vertices[f[:, 1]] - vertices[f[:, 0]], vertices[f[:, 2]] - vertices[f[:, 0]]), axis=1) / 2

    def measure(self, vertices):
        vertices = np.asarray(vertices)
        if vertices.shape != self.rest.shape or not np.isfinite(vertices).all():
            return dict(passes=False, violations=['nonfinite_or_wrong_shape'], regions={})
        lengths = np.linalg.norm(vertices[self.edges[:, 0]] - vertices[self.edges[:, 1]], axis=1)
        areas = self.area(vertices)
        rows, violations = {}, []
        for name, (e, t) in self.regions.items():
            ratio, ar = lengths[e] / self.lengths[e], areas[t] / self.areas[t]
            row = dict(fraction_edges_over2=float((ratio > 2).mean()), fraction_edges_below_half=float((ratio < .5).mean()), fraction_triangles_below_tenth=float((ar < .1).mean()), edge_ratio_p95=float(np.percentile(ratio, 95)))
            rows[name] = row
            violations.extend(f'{name}:{key}' for key, maximum in self.thresholds.items() if row[key] > maximum)
        return dict(passes=not violations, violations=violations, regions=rows)
