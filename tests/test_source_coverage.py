from copy import deepcopy
import pytest
from animagic.source_coverage import assess_coverage, compose, evaluate, file_hash


@pytest.fixture
def doc(tmp_path):
    (tmp_path/'source.mp4').write_bytes(b'fixture source, not video')
    (tmp_path/'review.json').write_text('review fixture')
    source = {'path': 'source.mp4', 'sha256': file_hash(tmp_path/'source.mp4')}
    contract = {'requirement': 'end_hold', 'scope': 'visible_2d', 'method': 'ordered_frames',
        'source': source, 'fps': [24,1], 'frame_count': 121, 'required_frames': list(range(96,121)),
        'interval_mode': 'every_frame', 'channels': ['standing_pose', 'temporal_stillness']}
    entry = {k: deepcopy(contract[k]) for k in ('requirement','scope','method','source','fps')}
    entry.update(reviewer='test reviewer', observation='Standing still in reviewed interval.',
        frames=list(range(96,121)), channels=['standing_pose','temporal_stillness'],
        evidence=[{'path':'review.json','sha256':file_hash(tmp_path/'review.json')}])
    return {'contract':contract,'reviews':[entry],'raw_verdict':'supported'}


def test_complete_coverage_keeps_advice_but_never_accepts(doc,tmp_path):
    result=evaluate(doc,tmp_path)
    assert result['effective_verdict']=='supported' and result['coverage']['complete']
    assert not result['gpu_dispatch'] and not result['asset_accepted']
    assert result['review_status']=='needs_review'


@pytest.mark.parametrize('change', ['missing', 'wrong_phase', 'endpoints', 'standing_only', 'hidden_side', 'wrong_fps', 'wrong_scope', 'wrong_method', 'wrong_requirement', 'other_source', 'no_reviewer', 'no_observation', 'stale_evidence'])
def test_missing_or_inapplicable_coverage_cannot_support(doc,tmp_path,change):
    e=doc['reviews'][0]
    if change=='missing': doc['reviews']=[]
    elif change=='wrong_phase': e['frames']=list(range(25))
    elif change=='endpoints': e['frames']=[96,120]
    elif change=='standing_only': e['channels']=['standing_pose']
    elif change=='hidden_side': doc['contract']['channels'].append('far_paw')
    elif change=='wrong_fps': e['fps']=[6,1]
    elif change=='wrong_scope': e['scope']='physical_3d'
    elif change=='wrong_method': e['method']='single_image'
    elif change=='wrong_requirement': e['requirement']='stand_return'
    elif change=='other_source': e['source']['sha256']='old'
    elif change=='no_reviewer': e['reviewer']=''
    elif change=='no_observation': e['observation']=''
    elif change=='stale_evidence': (tmp_path/'review.json').write_text('changed')
    result=evaluate(doc,tmp_path)
    assert result['effective_verdict']=='unknown'
    assert result['raw_verdict']=='supported'


def test_channels_and_frames_cannot_be_union_combined_incorrectly(doc,tmp_path):
    first=doc['reviews'][0]; second=deepcopy(first)
    first.update(frames=[96], channels=['standing_pose'])
    second.update(frames=list(range(97,121)), channels=['temporal_stillness'])
    doc['reviews'].append(second)
    result=evaluate(doc,tmp_path)
    assert result['effective_verdict']=='unknown'
    assert result['coverage']['missing_frames_by_channel']['temporal_stillness']==[96]


@pytest.mark.parametrize('verdict',['contradicted','conflicting','unknown'])
def test_partial_coverage_does_not_erase_negative_or_unknown_advice(doc,tmp_path,verdict):
    doc.update(raw_verdict=verdict,reviews=[])
    assert evaluate(doc,tmp_path)['effective_verdict']==verdict


def test_changed_source_invalidates_advice(doc,tmp_path):
    (tmp_path/'source.mp4').write_bytes(b'changed')
    assert evaluate(doc,tmp_path)['effective_verdict']=='unknown'


@pytest.mark.parametrize('bad',[[],[True],[float('nan')],[-1],[121],[96,96]])
def test_bad_frame_ids_rejected(doc,tmp_path,bad):
    doc['contract']['required_frames']=bad
    with pytest.raises(ValueError): evaluate(doc,tmp_path)


def test_cannot_sneak_gaps_into_every_frame_contract(doc,tmp_path):
    doc['contract']['required_frames']=[96,120]
    with pytest.raises(ValueError): evaluate(doc,tmp_path)


def test_declared_samples_are_explicitly_limited(doc,tmp_path):
    doc['contract'].update(required_frames=[96,120], interval_mode='declared_samples')
    doc['reviews'][0]['frames']=[96,120]
    result=evaluate(doc,tmp_path)
    assert result['coverage']['complete']
    assert result['coverage']['interval_mode']=='declared_samples'


def test_no_path_escape(doc,tmp_path):
    doc['contract']['source']['path']='../outside.mp4'
    with pytest.raises(ValueError): evaluate(doc,tmp_path)
