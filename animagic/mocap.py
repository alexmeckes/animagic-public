"""MoCapAnything contracts and rotation decoding, without importing the model stack.

All positions used by the decoder are in armature coordinates. Learned positions
remain inferred evidence; preserving lengths does not validate the action.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from pathlib import Path

import numpy as np

from . import bvh
from .pose_decode import Hinge, decode_joints
from .stages.fit import build_bvh


def read_config(path):
    from .mocap_config import read_config as load
    return load(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def hashes(paths):
    """Hash actual contents, including runtime sources and checkpoint files."""
    files = []
    for path in paths:
        if path is None:
            continue
        p = Path(path).resolve()
        if p.is_dir():
            files += [f for f in sorted(p.rglob('*')) if f.is_file() and
                      '__pycache__' not in f.parts and '.git' not in f.parts and f.suffix != '.pyc']
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(p)
    return {str(p): sha(p) for p in files}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=str)+'\n')


def cached_stage(manifest, root, stage, contract, fn, *, refresh=False):
    """Immutable attempts, verified output bytes, and no model rerun on export retry."""
    fingerprint = hashlib.sha256(json.dumps(contract, sort_keys=True, default=str).encode()).hexdigest()
    previous = manifest.get(stage)
    if not refresh and previous and previous.get('fingerprint') == fingerprint:
        if all(Path(p).is_file() and sha(p) == h for p, h in previous['hashes'].items()):
            print(f'[animagic] {stage} (verified cache)', flush=True)
            return previous
    folder = Path(root)/stage/(fingerprint[:12]+'-'+uuid.uuid4().hex[:8])
    folder.mkdir(parents=True)
    write_json(folder/'contract.json', contract)
    manifest.start(stage)
    try:
        print(f'[animagic] {stage}: {folder}', flush=True)
        result = fn(folder)
        outputs = hashes([folder])
        result = dict(result, directory=str(folder.resolve()), fingerprint=fingerprint, hashes=outputs)
        write_json(folder/'receipt.json', result)
        return manifest.done(stage, result)
    except Exception as exc:
        write_json(folder/'failure.json', {'type': type(exc).__name__, 'error': str(exc)})
        manifest.fail(stage, str(exc))
        raise


def rotation(matrix):
    matrix = np.asarray(matrix, float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError('Invalid coordinate rotation')
    if not np.allclose(matrix.T@matrix, np.eye(3), atol=1e-5) or np.linalg.det(matrix) < .99999:
        raise ValueError('Coordinate frame must be a proper rotation')
    u, _, vt = np.linalg.svd(matrix)
    return u@vt


def fk(local, rest, parents):
    local = np.asarray(local)
    pos = np.zeros(local.shape[:-2]+(3,))
    global_r = np.zeros_like(local)
    for j, parent in enumerate(parents):
        if parent < 0:
            global_r[..., j, :, :] = local[..., j, :, :]
        else:
            global_r[..., j, :, :] = global_r[..., parent, :, :]@local[..., j, :, :]
            pos[..., j, :] = pos[..., parent, :] + np.einsum(
                '...ab,b->...a', global_r[..., parent, :, :], rest[j]-rest[parent])
    return pos, global_r


def rig_contract(rig, video_camera, reference_camera):
    # Refuse nonrigid armature transforms rather than silently mixing scaled axes.
    arm = rotation(rig.arm_world[:3, :3])
    if not np.allclose(rig.arm_world[3], [0, 0, 0, 1]):
        raise ValueError('Invalid armature transform')
    heads, parents = np.asarray(rig.heads, float), rig.parents
    decode_joints(heads, parents, heads[None])  # validate hierarchy/segments
    if not 2 <= len(heads) <= 150 or len(set(rig.bone_names)) != len(heads):
        raise ValueError('Expected 2..150 uniquely named joints')
    A = rotation(np.asarray(video_camera['matrix_world'])[:3, :3].T)@arm
    ref_A = rotation(np.asarray(reference_camera['matrix_world'])[:3, :3].T)@arm
    # Canonical axes are declared, not guessed from tails or character names.
    C = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])@arm
    rest = (heads-heads[0])@C.T
    scale = max(np.abs(rest@np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0],
                    [-np.sin(a), 0, np.cos(a)]]).T).max() for a in np.arange(12)*np.pi/6)
    if scale < 1e-10:
        raise ValueError('Zero rig scale')
    rest /= scale
    ref = (heads-heads[0])@ref_A.T/scale
    local = np.tile(np.eye(3), (len(heads), 1, 1))
    local[0] = ref_A@C.T
    neutral, gr = fk(local[None], rest, parents)
    if not np.allclose(neutral[0], ref, atol=1e-8) or not np.allclose(ref_A.T@gr[0]@C, np.eye(3), atol=1e-8):
        raise ValueError('Neutral reference coordinate roundtrip failed')
    offsets = rest.copy()
    offsets[1:] -= rest[parents[1:]]
    return dict(heads=heads, parents=parents, names=np.array(rig.bone_names), A=A, ref_A=ref_A,
                C=C, scale=scale, rest=rest, offsets=offsets, ref=ref,
                ref6=local[:, :2, :].reshape(len(heads), 6))


def batch_values(z, joint_features, image_features, reference_features, edge, hop):
    J, T, M = len(z['parents']), len(image_features), 150
    def pad(a, fill=0):
        a = np.asarray(a)
        result = np.full((M,)+a.shape[1:], fill, dtype=a.dtype)
        result[:J] = a
        return result
    ref, r6 = pad(z['ref'].astype('float32')), pad(z['ref6'].astype('float32'))
    ancestor = np.zeros((M, M), bool)
    for j in range(J):
        parent = j
        while parent >= 0:
            ancestor[j, parent] = True
            parent = int(z['parents'][parent])
    hp, ep = np.full((M, M), 5, np.int64), np.full((M, M), 4, np.int64)
    hp[:J, :J], ep[:J, :J] = hop, edge
    static = np.zeros(M, bool)
    static[0] = True
    return dict(position=np.repeat(ref[None], T, 0), ref_position=ref, joint_mask=np.arange(M)<J,
        ancestor_mask=ancestor, J_valid=np.int32(J), global_scale=np.float32(z['scale']),
        graph_hop=hp, graph_edge=ep, joint_t5embed=pad(joint_features),
        static_rot_joint_mask=np.zeros(M, bool), static_pos_joint_mask=static,
        memory_pose=ref[None], memory_rot6d=r6[None], rot6d_a=np.repeat(r6[None], T, 0), ref_rot6d_a=r6,
        parent_a=pad(z['parents'].astype('int64'), -2), offset_a=pad(z['offsets'].astype('float32')),
        image_embed=image_features, ref_image_embed=reference_features)


def rotation6d(value):
    value = np.asarray(value, float)
    if value.shape[-1] != 6 or not np.isfinite(value).all():
        raise ValueError('Invalid 6D rotations')
    a, b = value[..., :3], value[..., 3:]
    an = np.linalg.norm(a, axis=-1, keepdims=True)
    if np.any(an < 1e-8):
        raise ValueError('Degenerate 6D rotation first row')
    a = a/an
    b = b-np.sum(a*b, axis=-1, keepdims=True)*a
    bn = np.linalg.norm(b, axis=-1, keepdims=True)
    if np.any(bn < 1e-8):
        raise ValueError('Degenerate 6D rotation second row')
    b /= bn
    return np.stack([a, b, np.cross(a, b)], axis=-2)


def decode_prediction(rig, rig_input, raw_path, out, decoder='geometric', hinges_path=None):
    out = Path(out)
    z, raw = np.load(rig_input), np.load(raw_path)
    if not np.array_equal(z['parents'], rig.parents) or not np.array_equal(z['names'], rig.bone_names) or not np.allclose(z['heads'], rig.heads, atol=1e-10, rtol=0):
        raise ValueError('Prediction rig does not match current rig')
    pos, r6 = raw['position'], raw['rot6d']
    T, J = pos.shape[:2]
    if pos.shape != (T, rig.n_bones, 3) or T < 2 or r6.shape != (T, J, 6) or not np.isfinite(pos).all():
        raise ValueError('Invalid prediction shapes or values')
    fps = float(z['fps'])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid source timing')
    local = rotation6d(r6)
    learned_pos, learned_global = fk(local, z['rest'], rig.parents)
    learned_pos = learned_pos*float(z['scale'])@z['A']+rig.heads[0]
    learned_R = z['A'].T@learned_global@z['C']
    inferred = pos*float(z['scale'])@z['A']+rig.heads[0]
    hinges = []
    if decoder == 'anatomical':
        index = {n: j for j, n in enumerate(rig.bone_names)}
        for h in json.loads(Path(hinges_path).read_text())['hinges']:
            hinges.append(Hinge(*(index[h[k]] for k in ('upper', 'joint', 'end')),
                                tuple(h['axis']), tuple(h['limits_deg'])))
    elif decoder not in ('geometric', 'learned') or hinges_path is not None:
        raise ValueError('Invalid decoder/profile combination')
    decoded = decode_joints(rig.heads, rig.parents, inferred, hinges=hinges)
    if decoder == 'learned':
        R, positions = learned_R, learned_pos
    else:
        R, positions = decoded['R'], decoded['position']
    rest_lengths = np.linalg.norm(rig.heads[1:]-rig.heads[rig.parents[1:]], axis=-1)
    lengths = np.linalg.norm(positions[:, 1:]-positions[:, rig.parents[1:]], axis=-1)
    length_error = float(np.abs(lengths-rest_lengths).max())
    orthogonality = float(np.abs(R.swapaxes(-1, -2)@R-np.eye(3)).max())
    if length_error > 1e-5 or orthogonality > 1e-5 or np.any(np.linalg.det(R) < .99999):
        raise ValueError('Invalid decoded rotations or bone lengths')
    np.savez_compressed(out/'motion.npz', position=positions, R=R, t=positions-rig.heads,
                        inferred_position=inferred, learned_position=learned_pos, learned_R=learned_R,
                        fps=fps, weak_bend_plane=decoded['weak_bend_plane'],
                        missing_direction=decoded['missing_direction'], hinge_angles=decoded['hinge_angles'],
                        hinge_cosine_residual=decoded['hinge_cosine_residual'])
    bvh.write(build_bvh(rig, R, positions-rig.heads, fps), out/'motion.bvh')
    bvh.write(build_bvh(rig, learned_R, learned_pos-rig.heads, fps), out/'learned.bvh')
    loaded = bvh.load(out/'motion.bvh')
    p, _ = bvh.forward_kinematics(loaded)
    ids = [next(i for i, joint in enumerate(loaded.joints) if joint.name == n and not joint.end_site) for n in rig.bone_names]
    roundtrip = float(np.abs(p[:, ids]-positions).max())
    if roundtrip > 1e-4:
        raise ValueError('BVH roundtrip failed')
    report = dict(technical_status='passed', status='needs_review', decoder=decoder,
        root_trajectory='not recovered; root-relative', frames=T, fps=fps,
        bone_length_max_error=length_error, rotation_orthogonality_max=orthogonality, bvh_roundtrip_max=roundtrip,
        inferred_length_ratio_min=float((np.linalg.norm(inferred[:, 1:]-inferred[:, rig.parents[1:]], axis=-1)/rest_lengths).min()),
        agreement_to_inferred_joints=float(np.linalg.norm(positions-inferred, axis=-1).mean()),
        learned_agreement_to_inferred_joints=float(np.linalg.norm(learned_pos-inferred, axis=-1).mean()),
        weak_plane_frames=np.flatnonzero(decoded['weak_bend_plane'].any(1)).tolist(),
        missing_direction_frames=np.flatnonzero(decoded['missing_direction'].any(1)).tolist(),
        unobserved_leaf_orientations=[rig.bone_names[i] for i in decoded['unobserved_leaf_joints']],
        limitations=['Joint predictions and depth are inferred, not 3D truth.',
                     'No root travel, floor, contact or automatic loop closure.',
                     'No new skinning or deformation qualification; diagnostic export only.'])
    write_json(out/'diagnostics.json', report)
    return dict(bvh=str(out/'motion.bvh'), learned_bvh=str(out/'learned.bvh'),
                motion=str(out/'motion.npz'), diagnostics=str(out/'diagnostics.json'), frames=T, fps=fps)


def worker(config, stage, folder, **inputs):
    """Isolated, explicitly configured runtime; never install or download silently."""
    folder = Path(folder)
    request = dict(config=config.model_dump(mode='json'), stage=stage, out=str(folder.resolve()), **inputs)
    write_json(folder/'request.json', request)
    script = Path(__file__).parent/'remote/mocapanything_worker.py'
    with (folder/'worker.log').open('w') as log:
        try:
            subprocess.run([str(config.python), str(script), str(folder/'request.json')],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=config.timeout_seconds)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f'MoCapAnything {stage} failed; retained log: {folder / "worker.log"}') from exc
    return json.loads((folder/'result.json').read_text())
