import json
import pytest
from animagic.workflow import apply_workflow, record_review, STAGES


def candidate(tmp_path):
    asset=tmp_path/'asset.glb';asset.write_bytes(b'original')
    return {'quality':{'status':'passed'},'rig_qualification':{'status':'passed'},'candidate_export':{'glb':str(asset)},'export':{'glb':str(asset)}}


def test_numeric_success_does_not_approve_unreviewed_animation(tmp_path):
    summary=candidate(tmp_path);report=apply_workflow(summary,tmp_path)
    assert summary['status']=='needs_review' and not summary['export']
    assert summary['technical_status']=='passed' and summary['candidate_export']
    assert all(v=='not_checked' for v in report['reviews'].values())


def test_reviews_are_bound_to_inputs_and_rejection_survives_recheck(tmp_path):
    summary=candidate(tmp_path);source=tmp_path/'source';source.write_bytes(b'one')
    apply_workflow(summary,tmp_path,[source])
    for stage in STAGES: record_review(tmp_path,stage,'accepted','test reviewer','fixture review')
    summary=candidate(tmp_path);apply_workflow(summary,tmp_path,[source]);assert summary['status']=='passed'
    source.write_bytes(b'two')
    with pytest.raises(ValueError,match='changed'): record_review(tmp_path,'visual','accepted','reviewer','stale')
    apply_workflow(summary,tmp_path,[source]);assert summary['status']=='needs_review'
    record_review(tmp_path,'visual','rejected','user','bad feet')
    source.write_bytes(b'three');apply_workflow(summary,tmp_path,[source]);assert summary['status']=='rejected'
    assert not summary['export'] and summary['candidate_export']
    asset=tmp_path/'asset.glb';asset.write_bytes(b'new output');apply_workflow(summary,tmp_path,[source])
    assert summary['status']=='needs_review'
    assert json.loads((tmp_path/'reviews.json').read_text())[-1]['decision']=='rejected'


def test_failed_rig_cannot_be_overridden_by_review_records(tmp_path):
    summary=candidate(tmp_path);summary['rig_qualification']['status']='needs_review'
    apply_workflow(summary,tmp_path)
    for stage in STAGES: record_review(tmp_path,stage,'accepted','fixture','reviewed')
    apply_workflow(summary,tmp_path)
    assert summary['status']=='needs_review' and not summary['export']


def test_rejection_immediately_withdraws_existing_accepted_summary(tmp_path):
    summary=candidate(tmp_path);apply_workflow(summary,tmp_path)
    for stage in STAGES:record_review(tmp_path,stage,'accepted','fixture','reviewed')
    apply_workflow(summary,tmp_path);assert summary['status']=='passed'
    (tmp_path/'summary.json').write_text(json.dumps(summary))
    record_review(tmp_path,'visual','rejected','user','boot visibly splits')
    updated=json.loads((tmp_path/'summary.json').read_text())
    assert updated['status']=='rejected' and not updated['export'] and updated['candidate_export']
