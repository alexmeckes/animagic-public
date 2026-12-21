"""Hash-bound review evidence, separate from export's numeric eligibility."""
import hashlib
import json
from pathlib import Path
from datetime import datetime, timezone

STAGES = ('source', 'motion', 'deformation', 'playback', 'engine', 'visual')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evidence_context(inputs):
    evidence = {str(Path(p).resolve()): digest(p) for p in inputs if p and Path(p).is_file()}
    return evidence, hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()


def apply_workflow(summary, directory, inputs=()):
    """Always preserve candidate access; missing or stale reviews cannot approve it."""
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    candidates = summary.get('candidate_export', {})
    paths = list(inputs)+[p for p in candidates.values() if isinstance(p, str)]
    # Saved reports pin effective masks/settings in addition to source file bytes.
    for p in (directory/'workflow_inputs.json', directory/'motion_diagnostics.json'):
        if p.exists(): paths.append(p)
    for report in summary.get('observations', []):
        if report.get('report'): paths.append(report['report'])
    evidence, fingerprint = evidence_context(paths)
    artifacts = {k: digest(p) for k, p in candidates.items() if k in ('glb','abc','bvh') and Path(p).is_file()}
    record_path = directory/'reviews.json'
    records = json.loads(record_path.read_text()) if record_path.exists() else []
    current = [r for r in records if r.get('fingerprint') == fingerprint]
    decisions = {stage: next((r['decision'] for r in reversed(current) if r.get('stage') == stage), 'not_checked') for stage in STAGES}
    # A rejected output remains rejected when checks or sidecar inputs change.
    rejection = [r for r in records if r.get('decision') == 'rejected' and
                 any(h in artifacts.values() for h in r.get('artifact_hashes', {}).values())]
    technical = summary.get('quality', {}).get('status', 'needs_review')
    rig_ok = summary.get('rig_qualification', {}).get('status') == 'passed'
    accepted = bool(artifacts) and technical == 'passed' and rig_ok and all(d == 'accepted' for d in decisions.values()) and not rejection
    status = 'rejected' if rejection or 'rejected' in decisions.values() else 'passed' if accepted else 'needs_review'
    report = {'version': 1, 'status': status, 'technical_status': technical, 'fingerprint': fingerprint,
              'inputs': evidence, 'artifact_hashes': artifacts, 'reviews': decisions,
              'persistent_rejections': rejection, 'rig_qualified': rig_ok,
              'uncertainties': summary.get('uncertainties', []),
              'next_action': 'Review the failed or unchecked layer on this exact candidate; preserve prior rejection.',
              'scope': 'Numeric eligibility never supplies semantic, visual or target-engine acceptance.'}
    (directory/'workflow.json').write_text(json.dumps(report, indent=2)+'\n')
    summary['technical_status'] = technical
    eligible = summary.get('export') or summary.get('technical_export', {})
    summary['technical_export'] = eligible if technical == 'passed' else {}
    summary['status'] = status
    summary['export'] = eligible if accepted else {}
    summary['workflow'] = {'status': status, 'report': str(directory/'workflow.json'), 'reviews': decisions}
    return report


def record_review(directory, stage, decision, reviewer, reason):
    if stage not in STAGES or decision not in ('accepted','rejected','needs_review') or not reviewer.strip() or not reason.strip():
        raise ValueError('A review requires a valid stage/decision, reviewer and concrete reason')
    directory = Path(directory); report = json.loads((directory/'workflow.json').read_text())
    # Do not record acceptance against a stale asset/context.
    evidence, fingerprint = evidence_context(report['inputs'])
    if fingerprint != report['fingerprint']: raise ValueError('Evidence changed; rerun checks before recording a review')
    path = directory/'reviews.json'; records = json.loads(path.read_text()) if path.exists() else []
    record = {'stage': stage, 'decision': decision, 'reviewer': reviewer, 'reason': reason,
              'fingerprint': fingerprint, 'artifact_hashes': report['artifact_hashes'],
              'recorded_at': datetime.now(timezone.utc).isoformat()}
    records.append(record); path.write_text(json.dumps(records, indent=2)+'\n')
    summary_path = directory/'summary.json'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        apply_workflow(summary, directory, report['inputs'])
        summary_path.write_text(json.dumps(summary, indent=2)+'\n')
    return record
