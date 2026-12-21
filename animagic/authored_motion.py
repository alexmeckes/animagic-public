"""Experimental recipe-driven motion and bounded video fitting, entirely local.

Recipes supply action/anatomical priors. They are not inferred video motion.
All bone rotations are armature-space deltas, composed with actor heading before
segment alignment so both the centerline and the skinned surface follow a turn.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .camera import PinholeCamera
from .rig import load_rig
from .workflow import apply_workflow, digest


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class Pinned(Strict):
    path: Path
    sha256: str = Field(pattern=r'^[0-9a-f]{64}$')


class Parameter(Strict):
    low: float
    high: float
    default: float

    @model_validator(mode='after')
    def bounds(self):
        if not self.low <= self.default <= self.high or self.low == self.high:
            raise ValueError('Parameter needs low < high and a default inside its bounds')
        return self


class Expression(Strict):
    offset: float = 0
    terms: dict[str, float] = Field(default_factory=dict)


Value = float | Expression


class Channel(Strict):
    kind: Literal['constant', 'pchip', 'smoothstep', 'sine', 'sum', 'window']
    values: list[Value] = Field(default_factory=list)
    times: list[float] = Field(default_factory=list)
    terms: dict[str, float] = Field(default_factory=dict)


class Turn(Strict):
    axis: Literal['x', 'y', 'z']
    channel: str


class Chain(Strict):
    upper: str
    lower: str
    end: str
    followers: list[str] = Field(default_factory=list)
    pole: tuple[float, float, float]
    lift: str


class Point(Strict):
    frame: int = Field(ge=0, strict=True)
    point: str
    uv: tuple[float, float]
    sigma_px: float = Field(gt=0)
    split: Literal['fit', 'heldout']
    evidence: str = Field(min_length=1)


class Source(Strict):
    video: Pinned
    annotations: Pinned
    camera: Pinned  # PinholeCamera.as_dict(), native video coordinates


class Recipe(Strict):
    version: Literal[1] = 1
    name: str
    rig: Pinned
    rigging_provenance: str = Field(min_length=1)
    # Version 1 explicitly requires identity armature and a Z-up rig. Coordinates
    # and lengths belong to the pinned rig; there is no silent anatomical mapping.
    coordinates: Literal['identity-armature-z-up']
    frames: int = Field(ge=2)
    fps: float = Field(gt=0)
    parameters: dict[str, Parameter]
    channels: dict[str, Channel]
    heading: str
    root_offset: tuple[str, str, str]
    root_heading_offset: tuple[str, str, str]
    rotations: dict[str, list[Turn]]
    chains: list[Chain] = Field(min_length=1)
    anchors: dict[str, list[int]]
    source: Source | None = None
    prior_weight: float = Field(default=.5, ge=0)
    reach_scale: float = Field(gt=0)
    max_nfev: int = Field(default=120, ge=1, le=1000)
    assumptions: list[str] = Field(min_length=1)
    unknowns: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def contract(self):
        known = set()
        for name, channel in self.channels.items():
            n = len(channel.times)
            if channel.kind == 'constant' and (len(channel.values) != 1 or n or channel.terms):
                raise ValueError(f'Invalid constant channel {name}')
            if channel.kind in ('pchip', 'smoothstep', 'sine'):
                count = 1 if channel.kind == 'sine' else n
                if (n < 2 or any(b <= a for a, b in zip(channel.times, channel.times[1:]))
                        or channel.times[0] < 0 or channel.times[-1] > self.frames-1
                        or len(channel.values) != count or channel.terms
                        or (channel.kind != 'pchip' and n != 2)):
                    raise ValueError(f'Invalid curve channel {name}')
            if channel.kind in ('sum', 'window'):
                if channel.values or not channel.terms or set(channel.terms)-known:
                    raise ValueError(f'Channel {name} must refer to earlier channels')
                if channel.kind == 'sum' and n:
                    raise ValueError(f'Sum {name} cannot have times')
                if channel.kind == 'window' and (n != 2 or not 0 <= channel.times[0] < channel.times[1] <= self.frames-1):
                    raise ValueError(f'Invalid window {name}')
            for value in channel.values:
                if isinstance(value, Expression) and set(value.terms)-self.parameters.keys():
                    raise ValueError(f'Unknown parameter in {name}')
            known.add(name)
        refs = [self.heading, *self.root_offset, *self.root_heading_offset]
        refs += [r.channel for turns in self.rotations.values() for r in turns]
        refs += [c.lift for c in self.chains]
        if set(refs)-known:
            raise ValueError('Unknown motion channel')
        claimed = set(self.rotations)
        for chain in self.chains:
            bones = [chain.upper, chain.lower, chain.end, *chain.followers]
            if len(set(bones)) != len(bones) or claimed.intersection(bones):
                raise ValueError('Duplicate rotation/IK ownership')
            if np.linalg.norm(chain.pole) < 1e-10:
                raise ValueError('IK needs a nonzero pole')
            claimed.update(bones)
        return self


def align_vectors(a, b):
    """Shortest arc with an explicit 180-degree branch, not an identity fallback."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-12:
        raise ValueError('Cannot align a zero-length segment')
    a, b = a/np.linalg.norm(a), b/np.linalg.norm(b)
    cross = np.cross(a, b)
    sine, cosine = np.linalg.norm(cross), np.clip(a@b, -1, 1)
    if sine < 1e-10:
        if cosine > 0:
            return np.eye(3)
        axis = np.cross(a, np.eye(3)[np.argmin(abs(a))])
        return Rotation.from_rotvec(axis/np.linalg.norm(axis)*np.pi).as_matrix()
    return Rotation.from_rotvec(cross/sine*np.arctan2(sine, cosine)).as_matrix()


def pinned_path(pin, directory):
    path = (directory/pin.path).resolve()
    if digest(path) != pin.sha256:
        raise ValueError(f'Changed pinned input: {path}')
    return path


class AuthoredMotion:
    def __init__(self, recipe: Recipe, rig):
        self.recipe, self.rig = recipe, rig
        if (not np.allclose(rig.arm_world, np.eye(4), atol=1e-8)
                or rig.parents[0] != -1
                or any(not 0 <= p < j for j, p in enumerate(rig.parents[1:], 1))
                or len(set(rig.bone_names)) != rig.n_bones
                or not np.isfinite(rig.heads).all()
                or not np.isfinite(rig.weights).all() or np.any(rig.weights < 0)
                or not np.allclose(rig.weights.sum(1), 1, atol=1e-5)):
            raise ValueError('Requires a finite, normalized, parent-first single-root identity-armature rig')
        self.index = {n: i for i, n in enumerate(rig.bone_names)}
        for name in recipe.rotations:
            if name not in self.index:
                raise ValueError(f'Unknown rotation bone: {name}')
        for c in recipe.chains:
            if any(n not in self.index for n in [c.upper, c.lower, c.end, *c.followers]):
                raise ValueError('Unknown IK bone')
            u, l, e = [self.index[n] for n in (c.upper, c.lower, c.end)]
            if rig.parents[l] != u or rig.parents[e] != l or u == 0:
                raise ValueError('IK chain must be consecutive and below root')
            if any(np.linalg.norm(rig.heads[b]-rig.heads[a]) < 1e-9 for a,b in [(u,l),(l,e)]):
                raise ValueError('Zero-length IK segment')
            prior = e
            for name in c.followers:
                child = self.index[name]
                if rig.parents[child] != prior:
                    raise ValueError('IK followers must be consecutive descendants of end')
                prior = child
        self.coeff = rig.weights[:, :, None]*(rig.verts_arm[:, None]-rig.heads[None])
        self.anchor_names = list(recipe.anchors)
        coeff, weights = [], []
        for name, ids in recipe.anchors.items():
            if (not ids or len(set(ids)) != len(ids) or min(ids) < 0 or max(ids) >= len(rig.verts_arm)):
                raise ValueError(f'Invalid pinned surface region: {name}')
            coeff.append(self.coeff[ids].mean(0)); weights.append(rig.weights[ids].mean(0))
        self.anchor_coeff = np.asarray(coeff).reshape(-1, rig.n_bones, 3)
        self.anchor_weights = np.asarray(weights).reshape(-1, rig.n_bones)
        self.names = list(recipe.parameters)
        self.low = np.array([p.low for p in recipe.parameters.values()])
        self.high = np.array([p.high for p in recipe.parameters.values()])
        self.default = np.array([p.default for p in recipe.parameters.values()])

    def channels(self, parameters, times):
        values = dict(zip(self.names, parameters, strict=True))
        def expression(v):
            return v if isinstance(v, float) else v.offset+sum(values[k]*a for k,a in v.terms.items())
        out = {}
        for name, c in self.recipe.channels.items():
            v = np.array([expression(x) for x in c.values])
            if c.kind == 'constant': y = np.full(len(times), v[0])
            elif c.kind == 'pchip': y = PchipInterpolator(c.times, v)(np.clip(times, c.times[0], c.times[-1]))
            elif c.kind in ('smoothstep', 'sine'):
                q = np.clip((times-c.times[0])/(c.times[1]-c.times[0]), 0, 1)
                y = v[0]*np.sin(np.pi*q) if c.kind == 'sine' else v[0]+(v[1]-v[0])*q*q*(3-2*q)
            else:
                y = sum(a*out[k] for k,a in c.terms.items())
                if c.kind == 'window': y = np.where((times>c.times[0]) & (times<c.times[1]), y, 0)
            out[name] = y
        return out

    def generate(self, parameters=None, times=None, *, extra_heading=0):
        p = self.default if parameters is None else np.asarray(parameters, float)
        t = np.arange(self.recipe.frames, dtype=float) if times is None else np.asarray(times, float)
        if (p.shape != self.default.shape or not np.isfinite(p).all() or t.ndim != 1 or not len(t)
                or not np.isfinite(t).all() or t.min() < 0 or t.max() > self.recipe.frames-1
                or not np.isfinite(extra_heading)):
            raise ValueError('Invalid parameters or sample times')
        c = self.channels(p, t); r = self.rig; T = len(t)
        yaw = Rotation.from_euler('z', (c[self.recipe.heading]+extra_heading)[:,None], degrees=True).as_matrix()
        origin = np.stack([c[n] for n in self.recipe.root_offset], -1)
        origin[:, 2] += r.heads[0, 2]
        root = origin + np.einsum('tij,tj->ti', yaw, np.stack([c[n] for n in self.recipe.root_heading_offset], -1))
        rotations = {}
        for name, turns in self.recipe.rotations.items():
            matrix = yaw.copy()
            for turn in turns:
                matrix = matrix @ Rotation.from_euler(turn.axis, c[turn.channel][:,None], degrees=True).as_matrix()
            rotations[self.index[name]] = matrix
        chains = {self.index[x.upper]: x for x in self.recipe.chains}
        G, P, reach = [], [], []
        for j, parent in enumerate(r.parents):
            pos = root if parent < 0 else P[parent]+np.einsum('tij,j->ti', G[parent], r.heads[j]-r.heads[parent])
            if j in chains:
                chain = chains[j]; l, e = self.index[chain.lower], self.index[chain.end]
                offset = r.heads[e]-r.heads[0]; offset[2] = 0
                target = np.einsum('tij,j->ti', yaw, offset)+origin
                # End follows heading in the horizontal plane; its lift is an
                # explicit action prior, independent of the root's squat curve.
                target[:, 2] = r.heads[e, 2]+c[chain.lift]
                upper, lower = r.heads[l]-r.heads[j], r.heads[e]-r.heads[l]
                a, b = np.linalg.norm(upper), np.linalg.norm(lower)
                axis = target-pos; distance = np.linalg.norm(axis, axis=-1)
                if np.any(distance < 1e-12): raise ValueError('IK target coincides with hip/shoulder')
                axis /= distance[:, None]
                epsilon = min(1e-6, min(a,b)*1e-4)
                d = np.clip(distance, abs(a-b)+epsilon, a+b-epsilon)
                reach.append(np.maximum(0, distance-(a+b))+np.maximum(0, abs(a-b)-distance))
                along = (a*a-b*b+d*d)/(2*d)
                height = np.sqrt(np.maximum(1e-12, a*a-along*along))
                pole = np.einsum('tij,j->ti', yaw, chain.pole)
                pole -= axis*np.sum(pole*axis, axis=-1)[:, None]
                if np.any(np.linalg.norm(pole, axis=-1) < 1e-10):
                    raise ValueError('IK pole is parallel to target; explicit alternate pole needed')
                pole /= np.linalg.norm(pole, axis=-1)[:, None]
                knee = pos+axis*along[:, None]+pole*height[:, None]
                ankle = pos+axis*d[:, None]
                rotations[j] = np.stack([align_vectors(y@upper, k-h)@y for y,k,h in zip(yaw,knee,pos)])
                rotations[l] = np.stack([align_vectors(y@lower, e-k)@y for y,e,k in zip(yaw,ankle,knee)])
                for n in [chain.end, *chain.followers]: rotations[self.index[n]] = yaw
            G.append(rotations.get(j, yaw if parent < 0 else G[parent])); P.append(pos)
        G, P = np.stack(G, 1), np.stack(P, 1)
        local = np.stack([G[:,j] if par < 0 else G[:,par].transpose(0,2,1)@G[:,j] for j,par in enumerate(r.parents)],1)
        anchors = np.einsum('tjab,njb->tna', G, self.anchor_coeff)+np.einsum('nj,tja->tna', self.anchor_weights, P)
        return dict(R=G, position=P, t=P-r.heads, local=local, points=anchors,
                    fps=self.recipe.fps, parameters=p, unreachable=np.stack(reach,-1),
                    bone_names=np.array(r.bone_names), point_names=np.array(self.anchor_names))

    def skin(self, motion):
        return np.einsum('tjab,njb->tna', motion['R'], self.coeff)+np.einsum('nj,tja->tna', self.rig.weights, motion['position'])


def source_errors(model, parameters, camera, rows):
    result = []
    for row in rows:
        point = model.generate(parameters, [row.frame])['points'][0, model.anchor_names.index(row.point)]
        if camera.to_camera(point)[2] >= -1e-6:
            raise ValueError('Observed point is behind the declared camera')
        uv = camera.project(point[None])[0]
        result.append(dict(frame=row.frame, point=row.point, split=row.split,
                           error_px=float(np.linalg.norm(uv-row.uv))))
    return {split: {'count': len(errors), 'mean_px': float(np.mean(errors)) if errors else None,
                    'max_px': float(max(errors)) if errors else None}
            for split in ('fit','heldout')
            for errors in [[x['error_px'] for x in result if x['split']==split]]} | {'rows': result}


def fit_parameters(model, camera, rows):
    # Remove held-out rows before constructing any optimization arrays. They
    # cannot determine sampling, parameters, loss weights or stopping conditions.
    rows = [r for r in rows if r.split == 'fit']
    if not rows: raise ValueError('Fitting requires reviewed fit observations')
    times = sorted({r.frame for r in rows})
    fi = [times.index(r.frame) for r in rows]
    ji = [model.anchor_names.index(r.point) for r in rows]
    target = np.array([r.uv for r in rows]); sigma = np.array([r.sigma_px for r in rows])
    def residual(p):
        z = model.generate(p, times); points = z['points'][fi,ji]
        if np.any(camera.to_camera(points)[:,2] >= -1e-6):
            raise ValueError('Fit bounds place observations behind camera; revise the recipe')
        uv = camera.project(points)
        return np.r_[((uv-target)/sigma[:,None]).ravel(),
                     model.recipe.prior_weight*(p-model.default)/(model.high-model.low),
                     z['unreachable'].ravel()/model.recipe.reach_scale]
    fit = least_squares(residual, model.default, bounds=(model.low,model.high),
                        max_nfev=model.recipe.max_nfev, loss='soft_l1', f_scale=1,
                        x_scale=model.high-model.low, diff_step=1e-4)
    return fit.x, dict(nfev=fit.nfev, converged=bool(fit.success), message=fit.message,
                      cost=float(fit.cost), fit_observations=len(rows),
                      saturated_parameters=[n for n,x,l,h in zip(model.names,fit.x,model.low,model.high)
                                            if min(x-l,h-x)/(h-l) < 1e-5])


def diagnostics(model, p):
    # Continuous recipe samples, not a claim about Blender's eventual baked curves.
    t = np.arange(0, model.recipe.frames-1+.25, .5)
    z = model.generate(p, t); v = model.skin(z); r = model.rig
    joint_length = np.linalg.norm(z['position'][:,1:]-z['position'][:,r.parents[1:]],axis=-1)
    rest_length = np.linalg.norm(r.heads[1:]-r.heads[r.parents[1:]],axis=-1)
    edges = np.unique(np.sort(np.concatenate([r.faces[:,[0,1]],r.faces[:,[1,2]],r.faces[:,[2,0]]]),axis=1),axis=0)
    lengths = np.linalg.norm(r.verts_arm[edges[:,0]]-r.verts_arm[edges[:,1]],axis=-1)
    edges, lengths = edges[lengths>1e-5], lengths[lengths>1e-5]
    stretch = np.linalg.norm(v[:,edges[:,0]]-v[:,edges[:,1]],axis=-1)/lengths if len(edges) else np.array([1.])
    # Heading equivariance about the per-time world root origin. Test all sampled
    # motion phases with nonzero translation, rather than zeroing fit parameters.
    sample = np.unique(np.linspace(0, model.recipe.frames-1, 13).astype(int))
    base = model.generate(p, sample); vertices = model.skin(base)
    origin = np.stack([model.channels(p,sample)[n] for n in model.recipe.root_offset],-1)
    origin[:,2] = 0
    heading_rows = []
    for angle in (-45.,90.,180.):
        Y = Rotation.from_euler('z',angle,degrees=True).as_matrix()
        rotated = model.generate(p,sample,extra_heading=angle)
        expected = (vertices-origin[:,None])@Y.T+origin[:,None]
        heading_rows.append({'degrees':angle,'vertex_max':float(np.linalg.norm(model.skin(rotated)-expected,axis=-1).max())})
    return dict(sample_step_frames=.5, sample_domain='continuous recipe, before Blender bake',
                bone_length_max_error=float(abs(joint_length-rest_length).max()),
                target_unreachable_max=float(z['unreachable'].max()),
                floor_penetration_max=float(max(0,r.verts_arm[:,2].min()-v[:,:,2].min())),
                edge_stretch_p99=float(np.percentile(stretch,99)),edge_stretch_max=float(stretch.max()),
                heading_controls=heading_rows,
                heading_control_passed=all(x['vertex_max'] < 1e-8*max(1.,r.diag) for x in heading_rows),
                not_checked=['surface contact schedule','self-intersections','native baked subframes',
                             'visual/action acceptance','target-engine playback'])


def run_authored(recipe_path, out, *, fit=False):
    recipe_path, out = Path(recipe_path).resolve(), Path(out).resolve()
    recipe = Recipe.model_validate_json(recipe_path.read_text())
    rig_path = pinned_path(recipe.rig, recipe_path.parent)
    model = AuthoredMotion(recipe, load_rig(rig_path))
    inputs = [recipe_path,rig_path,Path(__file__),Path(__file__).with_name('camera.py'),
              Path(__file__).with_name('rig.py'),Path(__file__).parent/'stages/fit.py',
              Path(__file__).with_name('bvh.py')]
    rows, camera = [], None
    if recipe.source:
        source_paths = [pinned_path(p,recipe_path.parent) for p in
                        (recipe.source.video,recipe.source.annotations,recipe.source.camera)]
        inputs += source_paths
        payload = json.loads(source_paths[1].read_text())
        rows = [Point.model_validate(x) for x in payload['labels']]
        camera_data = json.loads(source_paths[2].read_text())
        for k in ('R_wc','t_wc'): camera_data[k] = np.asarray(camera_data[k],float)
        camera = PinholeCamera(**camera_data)
        if (camera.R_wc.shape != (3,3) or camera.t_wc.shape != (3,)
                or not np.isfinite([camera.f_px,camera.cx,camera.cy]).all() or camera.f_px <= 0
                or not np.isfinite(camera.t_wc).all()
                or not np.allclose(camera.R_wc.T@camera.R_wc,np.eye(3),atol=1e-6)
                or not np.isclose(np.linalg.det(camera.R_wc),1,atol=1e-6)):
            raise ValueError('Invalid pinhole camera')
        from types import SimpleNamespace
        from .media import probe
        info = probe(SimpleNamespace(ffprobe_bin='ffprobe'),source_paths[0])
        if (info['n_frames'] != recipe.frames or not np.isclose(info['fps'],recipe.fps)
                or (info['width'],info['height']) != (camera.width,camera.height)):
            raise ValueError('Video timing/resolution does not match recipe and camera')
        if (len({(r.frame,r.point) for r in rows}) != len(rows)
                or any(r.point not in model.anchor_names or r.frame >= recipe.frames for r in rows)
                or any(not 0 <= r.uv[0] < camera.width or not 0 <= r.uv[1] < camera.height for r in rows)):
            raise ValueError('Duplicate, unknown, out-of-frame or out-of-image source observation')
        splits = {s:{r.frame for r in rows if r.split==s} for s in ('fit','heldout')}
        if splits['fit'] & splits['heldout']: raise ValueError('A reserved frame cannot also supply fit observations')
    if fit and not recipe.source: raise ValueError('--fit requires pinned source evidence')
    out.mkdir(parents=True,exist_ok=False)
    report = {'path':'video-conditioned authored motion (experimental)', 'rigging':recipe.rigging_provenance,
              'services_used':[], 'execution':'local NumPy/SciPy; existing rig reused',
              'assumptions':recipe.assumptions, 'unknowns':recipe.unknowns,
              'input_hashes':{str(p):digest(p) for p in inputs},
              'budget':recipe.max_nfev if fit else 0,
              'manual_inputs':['action recipe','bone correspondence','surface anchors','source observations','camera']}
    def save(name,p):
        from . import bvh
        from .stages.fit import build_bvh
        z = model.generate(p)
        np.savez_compressed(out/f'{name}.npz',**z)
        bvh.write(build_bvh(model.rig,z['R'],z['t'],recipe.fps),out/f'{name}.bvh')
        value = {'parameters':dict(zip(model.names,map(float,p))), 'diagnostics':diagnostics(model,p)}
        if camera: value['source']=source_errors(model,p,camera,rows)
        report[name]=value
    save('seed',model.default)
    if not report['seed']['diagnostics']['heading_control_passed']:
        raise ValueError('Seed fails full-surface heading control; fitting stopped')
    if fit:
        parameters, report['fit'] = fit_parameters(model,camera,rows)
        save('candidate',parameters)
    name = 'candidate' if fit else 'seed'
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    summary = {'quality':{'status':'needs_review'},'rig_qualification':{'status':'not_checked'},
               'candidate_export':{'bvh':str(out/f'{name}.bvh')},
               'uncertainties':['Authored action family and manual evidence; not arbitrary video recovery.',
                                'Source fit is not contact/deformation or delivered-playback acceptance.'],
               'report':str(out/'report.json')}
    apply_workflow(summary,out,inputs+[out/'report.json',out/f'{name}.npz'])
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary
