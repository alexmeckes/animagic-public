"""Bounded surface-guided correction of tracked vertices; no anatomical oracle."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import diags, coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu
from experiments.shape_preserving_surface import ShapeFit

def normals(v, f):
    tri = v[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = np.zeros_like(v, dtype=float)
    for j in range(3):
        np.add.at(n, f[:, j], cross)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)

def target_surface(v, f, min_component_area_fraction):
    used, inv = np.unique(f, return_inverse=True)
    v = np.asarray(v[used], dtype=float)
    f = inv.reshape(f.shape)
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    graph = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v), len(v)))
    count, labels = connected_components(graph, directed=False)
    tri = v[f]
    areas = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)/2
    component_area = np.bincount(labels[f[:, 0]], weights=areas, minlength=count)
    valid = component_area[labels] / areas.sum() >= min_component_area_fraction
    return v, normals(v, f), valid, dict(
        surface_vertices=len(v), components=count,
        eligible_vertex_fraction=float(valid.mean()),
        excluded_surface_area_fraction=float(component_area[component_area/areas.sum() < min_component_area_fraction].sum()/areas.sum()))

class SurfaceTracker:
    def __init__(self, rest, faces, *, hops=4, surface_weight=.08, prediction_weight=.001,
                 iterations=60, max_distance_over_height=.20, min_normal_dot=.3,
                 min_component_area_fraction=.005):
        self.shape = ShapeFit(rest, faces, hops=hops, data_weight=surface_weight+prediction_weight, iterations=iterations)
        self.faces = faces
        self.height = float(np.ptp(rest[:, 2]))
        self.surface_weight, self.prediction_weight = surface_weight, prediction_weight
        self.iterations = iterations
        self.distance_limit = max_distance_over_height * self.height
        self.normal_limit = min_normal_dot
        self.component_limit = min_component_area_fraction
        a, b = self.shape.a, self.shape.b
        n = len(rest)
        self.allowed = coo_matrix((np.ones(2*len(a)), (np.r_[a,b], np.r_[b,a])), shape=(n,n)).tocsr()
        self.allowed.setdiag(1)
        self.allowed.sort_indices()

    def fit(self, prediction, target_vertices, target_faces):
        p, pn, eligible, target_info = target_surface(target_vertices, target_faces, self.component_limit)
        tree = cKDTree(p)
        y = np.asarray(prediction, dtype=float).copy()
        prediction = y.copy()
        history = []
        for it in range(self.iterations):
            distance, index = tree.query(y, workers=4)
            q = p[index]
            dot = np.einsum('ij,ij->i', normals(y, self.faces), pn[index])
            # A target point must return to this same local topological patch.
            # This detects many-to-one capture, not semantic left/right identity.
            _, back = cKDTree(y).query(q, workers=4)
            reciprocal = np.asarray(self.allowed[np.arange(len(y)), back]).ravel() > 0
            within = distance < self.distance_limit
            facing = dot >= self.normal_limit
            valid = within & facing & reciprocal & eligible[index]
            confidence = np.maximum(0, 1-(distance/self.distance_limit)**2)**2 * valid
            # Unmatched points have a proximal hold, not a fabricated surface match.
            targets = confidence[:,None]*q + (1-confidence[:,None])*y
            s = self.shape
            rotations = s.rotations(y)
            desired = np.einsum('eij,ej->ei', .5*(rotations[s.a]+rotations[s.b]), s.d)
            new = s.solve(s.B.T@(s.w[:,None]*desired) + self.surface_weight*targets + self.prediction_weight*prediction)
            assert np.isfinite(new).all()
            step = np.linalg.norm(new-y, axis=1)/self.height
            row = dict(iteration=it, accepted_fraction=float(valid.mean()),
                distance_rejected_fraction=float((~within).mean()), normal_rejected_fraction=float((~facing).mean()),
                reciprocal_rejected_fraction=float((~reciprocal).mean()), component_rejected_fraction=float((~eligible[index]).mean()),
                mean_confidence=float(confidence.mean()), step_max_over_height=float(step.max()),
                surface_nn_p95_over_height=float(np.percentile(distance,95)/self.height))
            history.append(row)
            y = new
            if step.max() < 1e-6:
                break
        return y, dict(target=target_info, iterations=len(history), converged=history[-1]['step_max_over_height'] < 1e-6,
                       history=history), dict(valid=valid, confidence=confidence, target_index=index)
