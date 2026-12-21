"""Match source animation vertices to a prepared rig without assuming export vertex order."""
import numpy as np
from scipy.spatial import cKDTree

from .rig import RigData


def align_vertices(rig: RigData, source: RigData, animated: np.ndarray) -> tuple[np.ndarray, dict]:
    """Permit reordering and seam splits only when rest geometry and skinning agree.

    This deliberately rejects decimation, changed skinning, and ambiguous matches whose
    animated trajectories differ. It is correspondence, not approximate retargeting.
    """
    if rig.bone_names != source.bone_names:
        raise ValueError('Source and prepared rig bone order differs')
    if animated.shape[1:] != source.verts_world.shape:
        raise ValueError('Ground-truth vertices do not match the source rest mesh')
    tolerance = max(np.linalg.norm(np.ptp(source.verts_world, axis=0)) * 1e-6, 1e-8)
    weight_tolerance = 1e-5
    # Identity also disambiguates coincident vertices when no export remapping happened.
    if (rig.verts_world.shape == source.verts_world.shape
            and np.max(np.abs(rig.verts_world - source.verts_world)) <= tolerance
            and np.max(np.abs(rig.weights - source.weights)) <= weight_tolerance):
        return animated, {'method': 'identity', 'source_vertices': len(source.verts_world),
                          'prepared_vertices': len(rig.verts_world)}
    candidates = cKDTree(source.verts_world).query_ball_point(rig.verts_world, tolerance)
    indices = []
    max_distance = max_weight_error = 0.0
    for i, possible in enumerate(candidates):
        possible = np.asarray(possible, dtype=int)
        if len(possible):
            delta = np.max(np.abs(source.weights[possible] - rig.weights[i]), axis=1)
            possible = possible[delta <= weight_tolerance]
        if not len(possible):
            raise ValueError(f'Prepared vertex {i} has no matching source rest position and skin weights; '
                             'ground-truth validation requires preserved geometry and skinning')
        choice = int(possible[0])
        if len(possible) > 1:
            motion_error = np.linalg.norm(animated[:, possible] - animated[:, choice, None], axis=-1).max()
            if motion_error > tolerance:
                raise ValueError(f'Ambiguous source correspondence for prepared vertex {i}: trajectories differ')
        indices.append(choice)
        max_distance = max(max_distance, float(np.linalg.norm(rig.verts_world[i] - source.verts_world[choice])))
        max_weight_error = max(max_weight_error, float(np.abs(rig.weights[i] - source.weights[choice]).max()))
    indices = np.asarray(indices)
    return animated[:, indices], {'method': 'rest_position_and_skin_weights',
                                  'source_vertices': len(source.verts_world), 'prepared_vertices': len(rig.verts_world),
                                  'unique_source_vertices_used': len(np.unique(indices)),
                                  'max_rest_distance': max_distance, 'max_skin_weight_error': max_weight_error}
