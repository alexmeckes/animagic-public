"""Explicit, versioned character anatomy for probes and opt-in motion constraints.

Profiles are assumptions reviewed for one rig, never inferred universal anatomy.
"""
import json
from pathlib import Path
import numpy as np
import torch


def descendants(rig, root):
    found = {rig.bone_names.index(root)}
    for b, p in enumerate(rig.parents):
        if p in found: found.add(b)
    return sorted(found)


def load_profile(path, rig):
    if path is None: return None
    profile = json.loads(Path(path).read_text()) if not isinstance(path, dict) else json.loads(json.dumps(path))
    if profile.get('version') != 1 or not profile.get('provenance'):
        raise ValueError('Profile requires version 1 and explicit provenance')
    names = set(rig.bone_names)
    for chain in profile['chains']:
        bones = chain['bones']
        if len(bones) != 3 or len(set(bones)) != 3 or not set(bones) <= names:
            raise ValueError('Each profile chain must name three distinct existing joints')
        for a, b in zip(bones, bones[1:]):
            if rig.bone_names.index(b) not in descendants(rig, a):
                raise ValueError(f'Profile chain is not connected: {a} -> {b}')
        axis = np.asarray(chain['axis'], float)
        if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1):
            raise ValueError('Profile bend axis must be a finite unit vector in armature space')
    for name, spec in profile.get('hinges', {}).items():
        axis = np.asarray(spec['axis'], float); limits = np.asarray(spec['limits_deg'], float)
        if name not in names or axis.shape != (3,) or not np.isclose(np.linalg.norm(axis), 1) or not np.isfinite(axis).all() or limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError('Invalid profile hinge')
    if not set(profile.get('helpers', [])) <= names:
        raise ValueError('Unknown helper bone')
    posture = profile.get('posture')
    if posture:
        if not set(posture['core']+[posture['heading']]) <= names:
            raise ValueError('Unknown posture bone')
        if not np.allclose(rig.arm_world, np.eye(4), atol=1e-8):
            raise ValueError('This posture profile requires identity armature transform and Z up')
        for box in posture['regions']:
            if not len(region_ids(rig, box)): raise ValueError('Empty posture surface region')
    return profile


def region_ids(rig, box):
    lo, hi = np.asarray(box['min'], float), np.asarray(box['max'], float)
    if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
        raise ValueError('Invalid fixed rest-space region box')
    return np.flatnonzero(((rig.verts_world >= lo) & (rig.verts_world <= hi)).all(1))


def probe_poses(rig, profile):
    """Anatomical chains skip independently rotating twist and legacy helpers."""
    poses = [np.zeros((rig.n_bones, 3))]; names = ['neutral']
    for chain in profile['chains']:
        ids = [rig.bone_names.index(n) for n in chain['bones']]; axis = np.array(chain['axis'])
        samples = {'lift': [-35, 0, 0], 'bend': [0, 90, 0], 'push_off': [25, 35, -25],
                   'landing': [-25, 65, -40], 'twist': [0, 0, 0]}
        for label, degrees in samples.items():
            pose = np.zeros((rig.n_bones, 3))
            pose[ids] = np.deg2rad(degrees)[:, None]*axis
            if label == 'twist':
                direction = rig.heads[ids[1]]-rig.heads[ids[0]]
                pose[ids[0]] = direction/np.linalg.norm(direction)*np.deg2rad(20)
            poses.append(pose); names.append(chain['name']+'_'+label)
    return np.stack(poses), names


class MotionPrior:
    """Opt-in anatomy/posture loss; no mesh-strain term or ground-truth input."""
    def __init__(self, rig, profile):
        self.rig = rig; self.profile = load_profile(profile, rig)
        self.ix = {n: i for i, n in enumerate(rig.bone_names)}
        self.moments = []
        for box in self.profile.get('posture', {}).get('regions', []):
            ids = region_ids(rig, box); w = rig.weights[ids]
            offset = np.einsum('vb,vbj->bj', w, rig.verts_arm[ids, None]-rig.heads[None])/len(ids)
            self.moments.append((offset, w.mean(0)))

    def __call__(self, aa, D, P):
        tensor = lambda a: torch.as_tensor(a, dtype=aa.dtype, device=aa.device)
        loss = aa.sum()*0
        for name, spec in self.profile.get('hinges', {}).items():
            angle = aa[:, self.ix[name]]; axis = tensor(spec['axis']); along = (angle*axis).sum(-1)
            lo, hi = np.deg2rad(spec['limits_deg'])
            loss = loss + 20*(angle-along[:, None]*axis).square().mean()
            loss = loss + 20*(torch.relu(lo-along).square()+torch.relu(along-hi).square()).mean()
        ids = [self.ix[n] for n in self.profile.get('helpers', [])]
        if ids: loss = loss + 5*aa[:, ids].square().mean()
        posture = self.profile.get('posture')
        if posture:
            forward = -D[:, self.ix[posture['heading']], :, 1]
            forward = torch.cat([forward[:, :2], forward[:, :1]*0], -1)
            forward = forward/forward.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            right = torch.stack([-forward[:, 1], forward[:, 0], forward[:, 0]*0], -1)
            up = D[:, [self.ix[n] for n in posture['core']], :, 2]
            lateral = torch.atan2((up*right[:, None]).sum(-1), up[..., 2])
            loss = loss + 120*torch.relu(lateral.abs()-np.deg2rad(posture['lateral_deg'])).square().mean()
            loss = loss + 30*lateral.mean(0).square().mean()
            centers = torch.stack([torch.einsum('tbij,bj->ti', D, tensor(o))+torch.einsum('b,tbj->tj', tensor(w), P) for o, w in self.moments], 1)
            axes = centers[:, 1:]-centers[:, :1]
            tilt = torch.atan2((axes*right[:, None]).sum(-1), axes[..., 2])
            loss = loss + 160*torch.relu(tilt.abs()-np.deg2rad(posture['surface_lateral_deg'])).square().mean()+35*tilt.mean(0).square().mean()
        return loss


def posture_report(rig, R, t, profile, vertices):
    profile = load_profile(profile, rig); p = profile.get('posture')
    if not p: return {'status': 'not_checked', 'reason': 'No declared posture profile'}
    ix = {n: i for i, n in enumerate(rig.bone_names)}
    forward = -R[:, ix[p['heading']], :, 1].copy(); forward[:, 2] = 0
    if np.any(np.linalg.norm(forward, axis=1) < 1e-8):
        return {'status': 'needs_review', 'reason': 'Body heading is vertical/undefined'}
    forward /= np.linalg.norm(forward, axis=1, keepdims=True)
    right = np.c_[-forward[:, 1], forward[:, 0], np.zeros(len(R))]
    def measure(axis):
        lateral = np.degrees(np.arctan2((axis*right).sum(-1), axis[:, 2]))
        pitch = np.degrees(np.arctan2((axis*forward).sum(-1), axis[:, 2]))
        return {'lateral_median_deg': float(np.median(lateral)), 'lateral_max_abs_deg': float(abs(lateral).max()),
                'forward_median_deg': float(np.median(pitch))}
    bones = {n: measure(R[:, ix[n], :, 2]) for n in p['core']}
    centers = [vertices[:, region_ids(rig, box)].mean(1) for box in p['regions']]
    surface = {box['name']: measure(center-centers[0]) for box, center in zip(p['regions'][1:], centers[1:])}
    return {'status': 'needs_review', 'bones': bones, 'surface': surface,
            'definition': 'Common horizontal body heading; forward pitch separate. Metrics do not establish dynamic balance.',
            'profile': profile['name']}
