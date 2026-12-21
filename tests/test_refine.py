from types import SimpleNamespace

import numpy as np
import pytest

from animagic.config import Settings
from animagic.stages import refine


@pytest.mark.parametrize('two_pass', [False, True])
@pytest.mark.parametrize('cleanup', ['none', 'root', 'lock', 'contact'])
def test_shared_policy_reuses_first_pass_axes_and_objective(monkeypatch, tmp_path, two_pass, cleanup):
    first = SimpleNamespace(R_world=np.ones((3, 2, 3, 3)), t_root=np.zeros((3, 2, 3)))
    second = SimpleNamespace(R_world=np.full((3, 2, 3, 3), 2.0), t_root=np.ones((3, 2, 3)))
    axes = np.array([[1., 0., 0.], [0., 0., 0.]])
    rig = SimpleNamespace(parents=np.array([-1, 0]))
    contacts = [{'marker': 'keep auxiliary constraints'}]
    views, seen = [{}], {}

    def derive(R, parents):
        assert R is first.R_world
        seen['axis_calls'] = seen.get('axis_calls', 0) + 1
        return axes

    def weights(rig, views, res, **kw):
        assert res is first
        views[0]['point_weights'] = np.array([0.2])

    def solve(rig, v, T, fps, path, **kw):
        assert kw['hinge_axes'] is axes
        assert kw['contacts'] is contacts
        assert 'point_weights' in v[0]
        seen['solve'] = True
        return second

    def clean(rig, res, **kw):
        assert res is (second if two_pass else first)
        assert kw['solve_kwargs']['contacts'] is contacts
        if two_pass:
            assert kw['solve_kwargs']['hinge_axes'] is axes
            assert kw['solve_kwargs']['w_hinge'] == 2.0
        else:
            assert 'hinge_axes' not in kw['solve_kwargs']
        seen['cleanup_mode'] = kw['mode']
        return {'R_world': res.R_world + 1, 't_all': res.t_root + 1, 'stats': {}}

    monkeypatch.setattr(refine, 'hinge_axes_from_motion', derive)
    monkeypatch.setattr(refine, 'pass2_inputs', weights)
    monkeypatch.setattr(refine, 'solve_ik_views', solve)
    monkeypatch.setattr(refine, 'cleanup_motion', clean)
    result = refine.refine_and_cleanup(rig, views, first, settings=Settings(two_pass=two_pass, cleanup=cleanup),
                                      T=3, fps=24, out_bvh=tmp_path/'fit.bvh', cleanup_bvh=tmp_path/'clean.bvh',
                                      front=np.array([0,-1,0]), solve_kwargs={'contacts':contacts})
    assert seen.get('axis_calls', 0) == int(two_pass)
    assert seen.get('solve', False) == two_pass
    assert seen.get('cleanup_mode', 'none') == cleanup
    assert (result.cleaned is not None) == (cleanup != 'none')
    if cleanup == 'none':
        assert result.R_world is result.refined.R_world
        assert result.t_all is result.refined.t_root
