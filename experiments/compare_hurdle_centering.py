"""Topology-independent deformation descriptors for frozen centering ablation.

Each run is measured relative to its own rest mesh. These descriptors support
visual review; they do not establish anatomical correctness or contact quality.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'experiments/out/dog_actionmesh_hurdle_endframe'
OUT = ROOT / 'experiments/out/dog_actionmesh_hurdle_centered'

def measure(folder):
    vertices_path = folder / 'output/deformations_vertices.npy'
    faces_path = folder / 'output/deformations_faces.npy'
    v = np.load(vertices_path)
    f = np.load(faces_path)
    assert len(v) == 31 and np.isfinite(v).all()
    assert f.min() >= 0 and f.max() < v.shape[1]
    edges = np.unique(np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    lengths = np.linalg.norm(v[:, edges[:, 0]] - v[:, edges[:, 1]], axis=-1)
    valid = lengths[0] > 1e-7
    ratio = lengths[:, valid] / lengths[0, valid]
    strain = np.abs(np.log(np.maximum(ratio, 1e-8)))
    extents = np.ptp(v, axis=1)
    # Same upstream coordinate conversion for both runs; Y is only a proxy for
    # fore/aft extent. Unlike edge strain this descriptor changes under rotation.
    per_frame = [dict(frame=i, time=i / 6,
                      edge_log_strain_p95=float(np.percentile(strain[i], 95)),
                      edge_ratio_p99=float(np.percentile(ratio[i], 99)),
                      fraction_edges_over_3x=float(np.mean(ratio[i] > 3)),
                      y_extent_ratio=float(extents[i, 1] / extents[0, 1]))
                 for i in range(len(v))]
    return dict(vertices=v.shape[1], triangles=len(f), measured_edges=int(valid.sum()),
                per_frame=per_frame, final=per_frame[-1],
                worst_edge_log_strain=max(per_frame, key=lambda r: r['edge_log_strain_p95']),
                hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [vertices_path, faces_path]})

def main():
    result = dict(baseline=measure(BASE), centered=measure(OUT),
                  scope='All 31 poses; edge ratios use each run own first pose/topology, no vertex correspondence across runs.',
                  limits=['Geometry descriptors are not an anatomical or contact pass.',
                          'Y extent depends on pose/orientation; edge strain is rigid-transform invariant.',
                          'Different image crop occupancy can change anchor mesh, so no single-cause attribution.'])
    (OUT / 'deformation-comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: {s: result[k][s] for s in ['final', 'worst_edge_log_strain']} for k in ['baseline', 'centered']}, indent=2))

if __name__ == '__main__':
    main()
