"""Replay one frozen TypeSafe error and save a new, separate scoped agent review.

No network calls or generation. Visual observations below were authored after
inspection of the ordered 25-frame sheet, not inferred by this script.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
from copy import deepcopy
from animagic.source_coverage import evaluate, file_hash

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'experiments/out/typesafe_source_coverage'
OLD=ROOT/'experiments/out/typesafe_source_review/20260917T012629480492Z/h04_bow_hold_unreviewed.json'
SOURCE=ROOT/'experiments/out/dog_actionmesh_bow_ground/source.mp4'
REVIEW=ROOT/'experiments/out/dog_actionmesh_bow_ground/source-review.json'
SHEET=OUT/'ending-sheet.png'


def artifact(path):
    return {'path':str(path.relative_to(ROOT)), 'sha256':file_hash(path)}


def save(path,value):
    with path.open('x') as f: f.write(json.dumps(value,indent=2)+'\n')


def main():
    output=OUT/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output.mkdir(parents=True,exist_ok=False)
    old=json.loads(OLD.read_text())
    assert old['typesafe']['consistency']=='supported'
    assert file_hash(SOURCE)==json.loads(REVIEW.read_text())['source_sha256']
    contract={'requirement':'end_hold','scope':'visible_source_2d','method':'ordered_frames',
        'source':artifact(SOURCE),'fps':[24,1],'frame_count':121,
        'required_frames':list(range(96,121)),'interval_mode':'every_frame',
        'channels':['standing_pose','temporal_stillness']}
    legacy={'contract':contract,'reviews':[], 'raw_verdict':old['typesafe']['consistency'],
        'verdict_origin':{'kind':'saved_typesafe_response','artifact':artifact(OLD)},
        'legacy_evidence':artifact(REVIEW),
        'coverage_mapping_note':'The saved review describes return by four seconds, but records no requirement-specific final-interval stillness observation. Empty review entries mean coverage is unestablished, not that a reviewer certainly never looked at these frames.'}
    save(output/'baseline-review.json',legacy)
    before=evaluate(legacy,ROOT)
    save(output/'baseline-result.json',before)
    entry={k:deepcopy(contract[k]) for k in ('requirement','scope','method','source','fps')}
    entry.update(reviewer='Codex',reviewed_at=datetime.now(timezone.utc).isoformat(),
        frames=list(range(96,121)),channels=['standing_pose','temporal_stillness'],
        evidence=[artifact(SHEET)],
        observation='Across the ordered 25-frame sheet (source frames 96 through 120, left to right then top to bottom), the dog remains standing. The tail visibly changes angle and tip position across the interval; the entire character is not motionless.',
        limits=['320-pixel-wide tiles; subtle motion below this review resolution is unqualified.',
            'Ordered-frame visual inspection, not real-time playback or a calibrated numerical motion threshold.',
            'Far-side paw contact and physical 3D support are not established.',
            'This is the original source video, not the transferred or skinned animation.'])
    fresh={'contract':contract,'reviews':[entry], 'raw_verdict':'contradicted',
        'verdict_origin':{'kind':'new_agent_visual_review','reviewer':'Codex'},
        'note':'Original prompt requested standing motionless for the last second. Small natural tail motion might be acceptable under a relaxed future contract, but the existing contract is retained.'}
    save(output/'ending-review.json',fresh)
    after=evaluate(fresh,ROOT)
    save(output/'ending-result.json',after)
    summary={'baseline_artifact':artifact(OLD),'source_artifact':artifact(SOURCE),
        'frozen_protocol':artifact(OUT/'protocol.json'),
        'implementation':artifact(ROOT/'animagic/source_coverage.py'),
        'baseline_raw':before['raw_verdict'],'baseline_effective':before['effective_verdict'],
        'new_review_coverage_complete':after['coverage']['complete'],
        'new_review_verdict':after['effective_verdict'],
        'live_typesafe_calls':0,'gpu_runs':0,'source_regenerations':0,
        'status':'coverage_guard_verified_on_known_failure_and_scoped_source_reinspection',
        'limits':['Not a fresh held-out animation or new TypeSafe accuracy evaluation.',
            'Removing this false support is a deterministic evidence-policy improvement, not a model improvement.',
            'Existing source rejection, workflow review and skeletal-fit failure remain unchanged.',
            'Helper is opt-in; no production generation or dispatch path is automatically intercepted.']}
    save(output/'summary.json',summary)
    print(json.dumps(summary,indent=2)); print(output)


if __name__=='__main__': main()
