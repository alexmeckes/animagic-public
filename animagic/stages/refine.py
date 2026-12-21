"""Shared refinement and cleanup policy for production and ground-truth validation."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..config import Settings
from ..rig import RigData
from .cleanup import cleanup_motion
from .ik import IKResult, hinge_axes_from_motion, pass2_inputs, solve_ik_views


@dataclass
class RefinementResult:
    refined: IKResult
    cleaned: dict | None
    hinge_axes: np.ndarray | None

    @property
    def R_world(self):
        return self.cleaned['R_world'] if self.cleaned is not None else self.refined.R_world

    @property
    def t_all(self):
        return self.cleaned['t_all'] if self.cleaned is not None else self.refined.t_root


def refine_and_cleanup(rig: RigData, views: list[dict], first_pass: IKResult, *, settings: Settings,
                       T: int, fps: float, out_bvh: Path, cleanup_bvh: Path,
                       front: np.ndarray, solve_kwargs: dict | None = None, log=None) -> RefinementResult:
    """Learn hinge axes once from pass 1, then reuse them through refinement and cleanup.

    Per-point weights/reassignments modify ``views`` as in the production pipeline. Extra
    objective terms (e.g. contacts or a 3D prior) remain active in both subsequent solves.
    """
    common = dict(solve_kwargs or {})
    if log is not None:
        common['log'] = log
    res = first_pass
    axes = None
    if settings.two_pass:
        pass2_inputs(rig, views, res, weights=settings.pass2_weights,
                     reassign=settings.pass2_reassign, hard_rejections=settings.hard_track_rejections, log=log)
        axes = hinge_axes_from_motion(res.R_world, rig.parents)
        if common.get('motion_profile'):
            from ..character_profile import load_profile
            profile = load_profile(common['motion_profile'], rig)
            for name, spec in profile.get('hinges', {}).items():
                axes[rig.bone_names.index(name)] = spec['axis']
        if log:
            log(f'pass 2 with hinge axes on {int(np.any(axes != 0, axis=1).sum())} bones')
        common.update(hinge_axes=axes, w_hinge=settings.hinge_weight)
        res = solve_ik_views(rig, views, T, fps, out_bvh, iters=settings.ik_iters, **common)
    cleaned = None
    if settings.cleanup != 'none':
        cleaned = cleanup_motion(rig, res, views=views, T=T, fps=fps, out_bvh=cleanup_bvh,
                                 mode=settings.cleanup, front=front, solve_kwargs=common, log=log)
    return RefinementResult(res, cleaned, axes)
