import numpy as np
import pytest

from animagic.stages.playback import find_locomotion_loop, seam_report, settled_end
from animagic.stages.video import VideoRequest, build_prompt
from animagic.stages.chain import generate_beats


def periodic(frames=42,period=17):
    phase=np.arange(frames)*2*np.pi/period
    v=np.zeros((frames,4,3))
    for foot in range(4):
        p=phase+(foot%2)*np.pi
        v[:,foot,0]=foot
        v[:,foot,1]=np.sin(p)
        v[:,foot,2]=.4*(1+np.cos(p))
    return v


def test_complete_cycle_excludes_repeated_endpoint_and_reduces_join_acceleration():
    v=periodic(frames=21)
    r=find_locomotion_loop(v,12,10,[[0],[1],[2],[3]])
    assert r['passed'] and r['frames']==17
    assert r['foot_phase_mismatches']==0
    assert r['seam']['seam_acceleration_pct_diag_per_frame2'] < seam_report(v,10)['seam_acceleration_pct_diag_per_frame2']
    assert len(v[r['start']:r['end_exclusive']])==17


@pytest.mark.parametrize('motion',['stationary','travel'])
def test_does_not_force_non_looping_clips_to_repeat(motion):
    v=np.zeros((30,4,3))
    if motion=='travel':
        v[:,:,0]=np.arange(30)[:,None]
    assert not find_locomotion_loop(v,12,10,[[0],[1],[2],[3]])['passed']


def test_settled_hold_requires_more_than_one_still_frame():
    v=periodic()
    v[-1]=v[-2]
    assert not settled_end(v,12,10)['passed']
    v[-13:]=v[-13]
    assert settled_end(v,12,10)['passed']
    mostly_still=np.zeros((20,200,3))
    mostly_still[:,0,0]=np.arange(20)
    assert not settled_end(mostly_still,12,10)['passed']


def test_generation_intent_is_explicit_and_invalid_modes_fail():
    loop=build_prompt(VideoRequest('walk',playback='loop'),'none')
    once=build_prompt(VideoRequest('walk then stop',playback='one-shot'),'none')
    assert 'three complete cycles' in loop and 'final second' not in loop
    assert 'final second' in once and 'Do not restart' in once
    with pytest.raises(ValueError):
        build_prompt(VideoRequest('walk',playback='forever'),'none')


def test_multiple_beats_cannot_silently_become_a_loop(tmp_path):
    with pytest.raises(ValueError,match='one steady action'):
        generate_beats(None,None,['walk','stop'],[],None,tmp_path,playback='loop')


def test_only_final_one_shot_beat_is_asked_to_settle(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from animagic.stages import chain
    captured=[]
    def generate(req,out):
        captured.append(req)
        return SimpleNamespace(provider='mock',endpoint='mock',request={},elapsed_s=0)
    monkeypatch.setattr(chain,'probe',lambda *a:{'duration':8})
    monkeypatch.setattr(chain,'extract_last_frame',lambda *a:a[-1])
    monkeypatch.setattr(chain,'concat_videos',lambda *a,**kw:None)
    settings=SimpleNamespace(start_mode='first_frame',clip_seconds=8,aspect='16:9',video_resolution=None,out_fps=24)
    result=generate_beats(settings,SimpleNamespace(generate=generate),['walk','look around'],[],None,tmp_path,playback='one-shot')
    assert [r.playback for r in captured]==[None,'one-shot']
    assert result['playback']=={'requested':'one-shot','validated':False}
