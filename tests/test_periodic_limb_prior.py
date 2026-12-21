import numpy as np
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('periodic_limb_prior', Path(__file__).resolve().parents[1]/'experiments/periodic_limb_prior.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
complete_gap = module.complete_gap


def sample(period=1.):
    fps=24.; t=np.arange(96)/fps
    poses=np.zeros((96,3,3))
    poses[:,0,0]=.4*np.sin(2*np.pi*t/period)
    poses[:,1,1]=.3*np.cos(2*np.pi*t/period+.4)
    poses[:,2,2]=.2*np.sin(2*np.pi*t/period+.7)
    missing=np.zeros(96,bool);missing[32:64]=True
    counts=np.where(missing,0,10)
    return poses,missing,counts,fps


def test_periodic_completion_recovers_withheld_motion_without_changing_observed_body():
    truth,missing,counts,fps=sample()
    damaged=truth.copy();damaged[missing,1]=0
    before=damaged.copy()
    repaired,report=complete_gap(damaged,[1],[0,2],counts,missing,fps)
    assert report['applied']
    assert abs(report['period_seconds']-1)<.02
    assert np.linalg.norm(repaired[missing,1]-truth[missing,1]) < np.linalg.norm(damaged[missing,1]-truth[missing,1])*.3
    np.testing.assert_array_equal(repaired[~missing],damaged[~missing])
    np.testing.assert_array_equal(repaired[:,[0,2]],damaged[:,[0,2]])
    np.testing.assert_array_equal(damaged,before)


def test_fully_unobserved_limb_abstains_and_does_not_invent_phase():
    poses,_,_,fps=sample()
    repaired,report=complete_gap(poses,[1],[0,2],np.zeros(96),np.ones(96,bool),fps)
    assert not report['applied'] and 'Insufficient' in report['reason']
    np.testing.assert_array_equal(repaired,poses)


def test_nonperiodic_donor_abstains():
    poses,missing,counts,fps=sample()
    poses[:,[0,2]]=np.random.default_rng(8).normal(0,.3,(96,2,3))
    repaired,report=complete_gap(poses,[1],[0,2],counts,missing,fps)
    assert not report['applied']
    np.testing.assert_array_equal(repaired,poses)


def test_unsupported_rotation_branch_abstains():
    poses,missing,counts,fps=sample();poses[:,1,0]=3.1
    _,report=complete_gap(poses,[1],[0,2],counts,missing,fps)
    assert not report['applied'] and 'branch' in report['reason']
