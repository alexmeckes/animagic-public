import json
from pathlib import Path

import numpy as np
import pytest
cv2=pytest.importorskip('cv2')

from animagic.video_observations import (Preparation,Policy,propagate,phase_proposals,
                                        admit_observations,prepare_observations)
from animagic.workflow import digest


def config(**kw):
    data=dict(video={'path':'reference.mp4','sha256':'0'*64},frames=15,fps=12,
        native_resolution=[128,128],seeds=[dict(frame=0,point='patch',uv=[40,60],sigma_px=4,
        split='fit',evidence='Synthetic exact identity')],assumptions=['Known translating patch'])
    data.update(kw);return Preparation.model_validate(data)


def clip(occluded=()):
    frames=np.full((15,128,128,3),230,np.uint8)
    rng=np.random.default_rng(18);patch=rng.integers(20,180,(21,21,3),dtype=np.uint8)
    for f in range(15):
        if f not in occluded:frames[f,50:71,30+f:51+f]=patch
    return frames


def test_known_translation_native_coordinates_and_reserved_frames():
    c=config(reserved_frames=[5]);rows,stops=propagate(clip(),c,np.ones(2))
    for r in rows[1:12]:
        assert r['state']=='proposed'
        np.testing.assert_allclose(r['uv'],[40+r['frame'],60],atol=.1)
    assert rows[5]['reserved'] and not stops
    assert rows[14]['state']=='gap' # bounded age, no silent continuation
    assert {r['point'] for r in rows}=={'patch'} # no invented other limb


def test_occlusion_stops_track_even_after_object_returns():
    rows,stops=propagate(clip(occluded=[6,7]),config(),np.ones(2))
    assert any(s['frame']==6 for s in stops)
    assert all(r['state']=='gap' for r in rows if r['frame']>=6)


def test_blank_features_are_not_confident_observations():
    rows,stops=propagate(np.full((15,128,128,3),230,np.uint8),config(),np.ones(2))
    assert all(r['state']=='gap' for r in rows[1:]) and stops


def test_synthetic_jump_phases_and_stationary_negative_control():
    frames=np.full((40,128,128,3),255,np.uint8)
    bottom=np.full(40,110);bottom[10:23]=[105,100,95,90,85,80,80,80,85,90,95,100,105]
    for f,b in enumerate(bottom):frames[f,b-50:b+1,50:80]=[20,70,150]
    phases=phase_proposals(frames,12)
    events={r['name']:r for r in phases['events']}
    assert phases['flight_intervals']==[(10,22)]
    assert events['takeoff']['frame']==10 and events['landing']['frame']==23
    assert 15<=events['apex']['frame']<=17
    still=np.repeat(frames[:1],40,0)
    assert phase_proposals(still,12)['events']==[]
    assert phase_proposals(np.full_like(frames,255),12)['status']=='unavailable'


@pytest.mark.parametrize('corrupt',['reserved_seed','heldout_seed','outside','duplicate','even_window'])
def test_invalid_setup_is_rejected(corrupt):
    d=config().model_dump()
    if corrupt=='reserved_seed':d['reserved_frames']=[0]
    if corrupt=='heldout_seed':d['seeds'][0]['split']='heldout'
    if corrupt=='outside':d['seeds'][0]['uv']=[-1,30]
    if corrupt=='duplicate':d['seeds']*=2
    if corrupt=='even_window':d['policy']['window']=20
    with pytest.raises(ValueError):Preparation.model_validate(d)


def review_fixture(tmp_path):
    video=tmp_path/'video';video.write_bytes(b'known clip')
    report={'kind':'unreviewed_video_observations','video':{'path':str(video),'sha256':digest(video)},
        'reserved_frames':[2],'limitations':['Synthetic test'],
        'proposals':[dict(id=f'patch:{f}',frame=f,point='patch',uv=[40+f,60] if f!=3 else None,
          sigma_px=4,state='gap' if f==3 else 'proposed',reserved=f==2) for f in range(4)]}
    p=tmp_path/'proposals.json';p.write_text(json.dumps(report))
    decision={'proposals_sha256':digest(p),'reviewer':'Test reviewer','reason':'Known rendered control inspected',
              'accepted_ids':['patch:1']}
    d=tmp_path/'decisions.json';d.write_text(json.dumps(decision))
    return p,d,decision


def test_review_admission_is_explicit_hash_bound_and_non_overwriting(tmp_path):
    p,d,decision=review_fixture(tmp_path);out=tmp_path/'observations.json'
    result=admit_observations(p,d,out);assert result['reviewed_fit_observations']==1
    labels=json.loads(out.read_text())['labels'];assert labels[0]['split']=='fit'
    with pytest.raises(FileExistsError):admit_observations(p,d,out)
    p.write_text(p.read_text()+' ')
    with pytest.raises(ValueError,match='changed proposals'):admit_observations(p,d,tmp_path/'other')


@pytest.mark.parametrize('ids',[['patch:2'],['patch:3'],['absent'],[],['patch:1','patch:1']])
def test_review_cannot_admit_reserved_missing_or_duplicate_points(tmp_path,ids):
    p,d,decision=review_fixture(tmp_path);decision['accepted_ids']=ids;d.write_text(json.dumps(decision))
    with pytest.raises(ValueError):admit_observations(p,d,tmp_path/'out')


def test_changed_source_rejected_before_preparation_creates_output(tmp_path):
    c=config().model_dump(mode='json');p=tmp_path/'reference.mp4';p.write_bytes(b'changed')
    setup=tmp_path/'config.json';setup.write_text(json.dumps(c))
    with pytest.raises(ValueError,match='Changed pinned'):prepare_observations(setup,tmp_path/'out')
    assert not (tmp_path/'out').exists()


def test_resized_tracking_returns_native_pixels():
    c=config(native_resolution=[256,256],seeds=[dict(frame=0,point='patch',uv=[80,120],
        sigma_px=4,split='fit',evidence='Exact synthetic native position')])
    rows,_=propagate(clip(),c,np.array([.5,.5]))
    np.testing.assert_allclose(rows[4]['uv'],[88,120],atol=.2)


def test_disagreeing_seed_paths_do_not_average_to_fake_evidence():
    frames=clip();frames[:,:,75:96]=230
    rng=np.random.default_rng(9);patch=rng.integers(20,180,(21,21,3),dtype=np.uint8)
    for f in range(15):frames[f,50:71,75:96]=patch
    seeds=config().model_dump()['seeds']
    seeds.append(dict(frame=10,point='patch',uv=[85,60],sigma_px=4,split='fit',evidence='Deliberately wrong identity'))
    rows,_=propagate(frames,config(seeds=seeds),np.ones(2))
    assert rows[5]['state']=='gap' and rows[5]['reason']=='seed_disagreement'


def test_source_change_invalidates_admission(tmp_path):
    p,d,_=review_fixture(tmp_path);(tmp_path/'video').write_bytes(b'new video')
    with pytest.raises(ValueError,match='Source changed'):admit_observations(p,d,tmp_path/'out')


def test_cli_preparation_does_not_initialize_provider(monkeypatch,tmp_path):
    from typer.testing import CliRunner
    from animagic.cli import app
    from animagic import pipeline,video_observations
    monkeypatch.setattr(pipeline,'get_backend',lambda *a:pytest.fail('Cloud backend initialized'))
    monkeypatch.setattr(pipeline,'get_provider',lambda *a:pytest.fail('Provider initialized'))
    monkeypatch.setattr(video_observations,'prepare_observations',lambda *a:{'status':'needs_review'})
    result=CliRunner().invoke(app,['prepare-video-observations','source.json',str(tmp_path/'out')])
    assert result.exit_code==0 and 'needs_review' in result.stdout
