"""Measured rejection gates; never a motion repair or proof of unobserved 3D.

Profiles pin face identities, evidence, timing and thresholds. Unknown coverage is
reported explicitly. Blender evaluates exported interpolation before these checks.
"""
from __future__ import annotations
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .camera import PinholeCamera
from . import vcache


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)


class PinnedFile(Strict):
    path: Path
    sha256: str = Field(pattern=r'^[a-f0-9]{64}$')


class Observation(Strict):
    seconds: float = Field(ge=0)
    region: str
    uv: tuple[float, float]
    split: Literal['fit', 'heldout']
    radius_px: float = Field(gt=0)


class MeasurementProfile(Strict):
    version: Literal[1] = 1
    rig_sha256: str = Field(pattern=r'^[a-f0-9]{64}$')
    frames: int = Field(ge=4)
    fps: float = Field(gt=0)
    substeps: int = Field(default=4, ge=2, le=16)
    regions: dict[str, list[int]]
    collision_pairs: list[tuple[str, str]]
    region_provenance: str = Field(min_length=1)
    source: PinnedFile | None = None
    camera: PinnedFile | None = None
    camera_view: str | None = None
    observations: list[Observation] = Field(default_factory=list)
    observation_provenance: str = Field(min_length=1)
    assumptions: list[str] = Field(min_length=1)
    # A baseline is measured at the same dense sample times, never interpolated here.
    baseline: PinnedFile | None = None
    raster_scale: int = Field(default=2, ge=1, le=8)
    min_visible_pixels: int = Field(default=1, ge=1)

    @model_validator(mode='after')
    def coverage(self):
        if not self.regions or not self.collision_pairs:
            raise ValueError('Explicit nonempty regions and collision pairs are required')
        for name, faces in self.regions.items():
            if not name or not faces or len(set(faces)) != len(faces) or min(faces) < 0:
                raise ValueError('Regions need nonempty unique face IDs')
        for a, b in self.collision_pairs:
            if a == b or a not in self.regions or b not in self.regions:
                raise ValueError('Collision pairs must name two distinct declared regions')
            if set(self.regions[a]) & set(self.regions[b]):
                raise ValueError('Collision regions must not share faces')
        identities = [(o.seconds, o.region) for o in self.observations]
        if len(set(identities)) != len(identities):
            raise ValueError('Duplicate source observation')
        for o in self.observations:
            if o.region not in self.regions or o.seconds > (self.frames-1)/self.fps:
                raise ValueError('Observation outside declared regions or clip interval')
        if self.observations and (not self.source or not self.camera or not self.camera_view):
            raise ValueError('Observed surface evidence requires a pinned source and camera')
        return self


def load_profile(path, rig_path, rig, frames, fps, source_video=None):
    path = Path(path).resolve()
    profile = MeasurementProfile.model_validate_json(path.read_text())
    if digest(rig_path) != profile.rig_sha256:
        raise ValueError('Measurement profile rig hash mismatch')
    if profile.frames != frames or abs(profile.fps-fps) > 1e-8:
        raise ValueError('Measurement profile timing mismatch')
    if max(max(ids) for ids in profile.regions.values()) >= len(rig.faces):
        raise ValueError('Measurement profile face outside rig topology')
    inputs = {str(path): digest(path), str(Path(rig_path).resolve()): digest(rig_path)}
    for ref in (profile.source, profile.camera, profile.baseline):
        if ref:
            ref.path = (path.parent/ref.path).resolve()
            if digest(ref.path) != ref.sha256:
                raise ValueError(f'Measurement input changed: {ref.path}')
            inputs[str(ref.path)] = ref.sha256
    if source_video and profile.source and digest(source_video) != profile.source.sha256:
        raise ValueError('Measurements refer to a different source video')
    return profile, inputs


class RegionRaster:
    """Full opaque surface depth; semantic faces do not see through unlabelled body.

    Compiles the bundled small C++ rasterizer once per source/platform hash. No
    dependency on experiment output binaries. Transparent materials are not modeled.
    """
    def __init__(self, faces, regions, camera, scale=2):
        self.camera, self.scale = camera, scale
        self.width, self.height = camera.width//scale, camera.height//scale
        if self.width < 1 or self.height < 1 or len(regions) > 255:
            raise ValueError('Unsupported raster dimensions or region count')
        self.faces = np.ascontiguousarray(faces, dtype=np.int32)
        self.names = list(regions)
        self.labels = np.zeros(len(faces), dtype=np.int32)
        for label, ids in enumerate(regions.values(), 1):
            if np.any(self.labels[ids]):
                raise ValueError('Visible surface regions must not overlap')
            self.labels[ids] = label
        source = Path(__file__).with_name('region_raster.cpp')
        key = digest(source)[:16] + '-' + sys.platform
        folder = Path(tempfile.gettempdir())/'animagic-raster'/key
        folder.mkdir(parents=True, exist_ok=True)
        libpath = folder/('raster.dylib' if sys.platform == 'darwin' else 'raster.so')
        if not libpath.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                output = Path(tmp)/libpath.name
                subprocess.run(['c++', '-std=c++11', '-O2', '-shared', '-fPIC', str(source), '-o', str(output)],
                               check=True, capture_output=True, timeout=60)
                output.replace(libpath)
        self.lib = ctypes.CDLL(str(libpath))
        self.call = self.lib.raster
        self.call.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
                             ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int,
                             ctypes.c_int, ctypes.POINTER(ctypes.c_ubyte)]
        self.call.restype = None

    def centers(self, vertices):
        c = self.camera.to_camera(vertices)
        depth = -c[:, 2]
        if not np.isfinite(c).all() or np.any(depth <= 1e-8):
            raise ValueError('Nonfinite or near-plane-crossing geometry; raster clipping is unavailable')
        xy = self.camera.project(vertices)/self.scale
        projected = np.ascontiguousarray(np.column_stack([xy, depth]), dtype=np.float64)
        out = np.zeros((self.height, self.width), dtype=np.uint8)
        self.call(projected.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                  self.faces.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                  self.labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int)), len(self.faces),
                  self.width, self.height, out.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))
        result = {}
        for label, name in enumerate(self.names, 1):
            y, x = np.where(out == label)
            result[name] = dict(pixels=len(x), uv=([float((x.mean()+.5)*self.scale),
                                                  float((y.mean()+.5)*self.scale)] if len(x) else None))
        return result


def summarize_visibility(rows, regions):
    """No denominator shrinkage: absent observations remain failures, never zeros."""
    groups = {}
    for region in regions:
        for split in ('fit', 'heldout'):
            rr = [r for r in rows if r['region'] == region and r['split'] == split]
            visible = [r for r in rr if r['error_px'] is not None]
            common = [r for r in visible if r.get('baseline_error_px') is not None]
            groups[f'{region}/{split}'] = dict(
                observations=len(rr), visible=len(visible), missing=len(rr)-len(visible),
                mean_error_px=float(np.mean([r['error_px'] for r in visible])) if visible else None,
                status='unavailable' if not rr else 'passed' if all(r['passed'] for r in rr) else 'failed',
                common_visible_count=len(common),
                common_candidate_mean_px=float(np.mean([r['error_px'] for r in common])) if common else None,
                common_baseline_mean_px=float(np.mean([r['baseline_error_px'] for r in common])) if common else None,
                newly_missing=sum(r['error_px'] is None and r.get('baseline_error_px') is not None for r in rr))
    coverage = {s: sum(r['split'] == s for r in rows) for s in ('fit', 'heldout')}
    regressions = [k for k, g in groups.items() if g['newly_missing'] or
                   (g['common_visible_count'] and g['common_candidate_mean_px'] > g['common_baseline_mean_px']+1e-6)]
    return dict(passed=bool(rows) and all(coverage.values()) and all(r['passed'] for r in rows) and not regressions,
                coverage=coverage, groups=groups, baseline_regressions=regressions, rows=rows,
                limitation='Visible surface centroids only; absent regions and hidden depth are unmeasured. '
                           'A pixel pass is not 3D recovery. Fit/heldout labels refer to supplied evidence.')


def measure_visibility(profile, cache):
    names = sorted({o.region for o in profile.observations})
    if not names:
        return dict(passed=False, reason='No checked source surface observations', rows=[])
    camera = PinholeCamera.from_blender(json.loads(profile.camera.path.read_text())['cameras'][profile.camera_view])
    raster = RegionRaster(cache['faces'], {n: profile.regions[n] for n in names}, camera, profile.raster_scale)
    baseline = vcache.load(profile.baseline.path) if profile.baseline else None
    if baseline and (baseline['verts'].shape != cache['verts'].shape or
                     not np.array_equal(baseline['faces'], cache['faces']) or abs(baseline['fps']-cache['fps']) > 1e-8):
        raise ValueError('Baseline needs identical dense timing and topology')
    verts = vcache.to_zup(cache['verts'], cache['up'])
    old = vcache.to_zup(baseline['verts'], baseline['up']) if baseline else None
    rendered, old_rendered, rows = {}, {}, []
    for o in profile.observations:
        index = int(np.floor(o.seconds*cache['fps']+.5))
        if index >= len(verts):
            raise ValueError('Source observation outside baked animation')
        if index not in rendered:
            rendered[index] = raster.centers(verts[index])
            if old is not None:
                old_rendered[index] = raster.centers(old[index])
        actual = rendered[index][o.region]
        visible = actual['pixels'] >= profile.min_visible_pixels
        error = float(np.linalg.norm(np.asarray(actual['uv'])-o.uv)) if visible else None
        before = old_rendered.get(index, {}).get(o.region)
        old_error = float(np.linalg.norm(np.asarray(before['uv'])-o.uv)) if before and before['pixels'] >= profile.min_visible_pixels else None
        rows.append(dict(**o.model_dump(), sample=index, sampled_seconds=index/cache['fps'],
                         timing_error_seconds=index/cache['fps']-o.seconds,
                         visible_pixels=actual['pixels'], projected_uv=actual['uv'], error_px=error, baseline_error_px=old_error,
                         passed=bool(visible and error <= o.radius_px)))
    return summarize_visibility(rows, names)


def check_measurements(settings, rig_path, rig, cache_path, profile_path, out_dir, *, frames, fps,
                       source_video=None, correspondence=False):
    """Shared fail-closed gates on an already evaluated dense artifact cache."""
    from .blender_runner import run_script
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = dict(checks={}, inputs={}, assumptions=[], not_checked=[
        'whole-mesh self-intersection outside declared pairs', 'volume containment',
        'unobserved source regions and hidden 3D depth'])
    result['implementation_hashes'] = {str(p): digest(p) for p in [Path(__file__),
        Path(__file__).with_name('region_raster.cpp'), Path(__file__).parent/'blender/measure_intersections.py',
        Path(__file__).parent/'blender/bake_vertices.py', Path(__file__).parent/'blender/_common.py',
        Path(__file__).with_name('camera.py')]}
    try:
        if not profile_path:
            raise ValueError('No measurement profile: collision regions and checked source evidence are unavailable')
        result['inputs'][str(Path(profile_path).resolve())] = digest(profile_path)
        profile, inputs = load_profile(profile_path, rig_path, rig, frames, fps, source_video)
        result['inputs'] = inputs
        result['assumptions'] = profile.assumptions
        if not correspondence:
            raise ValueError('Face correspondence to the pinned rig is unverified; no nearest-face substitution')
        cache = vcache.load(cache_path)
        if (len(cache['verts']) != (frames-1)*profile.substeps+1 or
            abs(cache['fps']-fps*profile.substeps) > 1e-8 or cache['faces'].shape != rig.faces.shape or
            not np.isfinite(cache['verts']).all()):
            raise ValueError('Dense cache timing/topology/finite-motion contract failed')
        # Face/corner identity was checked against pre-export samples by check_export.
        # Use rest seam groups even when glTF splits indices at UV/normal boundaries.
        _, groups = np.unique(np.round(rig.verts_world, 6), axis=0, return_inverse=True)
        contract = dict(regions=profile.regions, collision_pairs=profile.collision_pairs,
                        coincident_face_groups=groups[rig.faces].tolist())
        contract_path = out/'collision_contract.json'
        contract_path.write_text(json.dumps(contract))
        collision_path = out/'intersections.json'
        try:
            run_script(settings, 'measure_intersections', cache=str(cache_path), contract=str(contract_path),
                       out=str(collision_path), log_path=out/'intersections.log')
            collision = json.loads(collision_path.read_text())
            result['checks']['surface_intersections'] = {k: v for k, v in collision.items() if k != 'rows'}
            result['checks']['surface_intersections']['report'] = str(collision_path)
        except Exception as exc:
            result['checks']['surface_intersections'] = dict(passed=False, reason=f'{type(exc).__name__}: {exc}')
        try:
            visibility = measure_visibility(profile, cache)
            visibility_path = out/'visibility.json'
            visibility_path.write_text(json.dumps(visibility, indent=2, allow_nan=False)+'\n')
            result['checks']['source_surface_visibility'] = {k: v for k, v in visibility.items() if k != 'rows'}
            result['checks']['source_surface_visibility']['report'] = str(visibility_path)
        except Exception as exc:
            result['checks']['source_surface_visibility'] = dict(passed=False, reason=f'{type(exc).__name__}: {exc}')
    except Exception as exc:
        for key in ('surface_intersections', 'source_surface_visibility'):
            result['checks'][key] = dict(passed=False, reason=f'{type(exc).__name__}: {exc}')
    result['status'] = 'passed' if all(c['passed'] for c in result['checks'].values()) else 'needs_review'
    (out/'report.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result
