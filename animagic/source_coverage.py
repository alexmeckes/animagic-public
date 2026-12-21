"""Deterministic coverage guard for advisory source judgments, never acceptance.

python -m animagic.source_coverage --input review.json --output coverage.json
Paths in a review are relative to --root (default current directory).
Coverage metadata is reviewer-authored; this module does not inspect pixels.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

VERDICTS = {'supported', 'contradicted', 'unknown', 'conflicting'}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def artifact_current(record, root):
    path = (Path(root) / record['path']).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError('Artifact outside review root')
    return path.is_file() and file_hash(path) == record['sha256']


def frames(value, count):
    if not isinstance(value, list) or not value or any(type(f) is not int or not 0 <= f < count for f in value):
        raise ValueError('Frames must be explicit nonempty source-frame indices')
    if len(set(value)) != len(value):
        raise ValueError('Duplicate frames')
    return set(value)


def assess_coverage(contract, entries, root):
    """Require the cross product of requested frames and observable channels.

    A channel names the particular reviewed behavior/region, not just its visibility.
    For example standing_pose and temporal_stillness are separate channels.
    No percentage threshold, interpolation or extrapolation fills missing evidence.
    """
    count = contract['frame_count']
    if type(count) is not int or count < 1:
        raise ValueError('Invalid frame count')
    fps = contract['fps']
    if not isinstance(fps, list) or len(fps) != 2 or any(type(v) is not int or v <= 0 for v in fps):
        raise ValueError('FPS must be a positive integer numerator/denominator pair')
    required = frames(contract['required_frames'], count)
    channels = contract['channels']
    if not isinstance(channels, list) or not channels or len(set(channels)) != len(channels) or any(not isinstance(c, str) or not c.strip() for c in channels):
        raise ValueError('Explicit unique coverage channels required')
    for field in ('requirement', 'scope', 'method'):
        if not isinstance(contract[field], str) or not contract[field].strip():
            raise ValueError('Missing contract field')
    if contract.get('interval_mode') == 'every_frame' and required != set(range(min(required), max(required)+1)):
        raise ValueError('Every-frame contract cannot skip interior frames')
    if contract.get('interval_mode') not in {'every_frame', 'declared_samples'}:
        raise ValueError('Declare every_frame or declared_samples scope')
    source_current = artifact_current(contract['source'], root)
    covered = {channel: set() for channel in channels}
    ignored = []
    for i, entry in enumerate(entries):
        reason = None
        if not entry.get('reviewer', '').strip() or not entry.get('observation', '').strip():
            reason = 'missing_reviewer_or_observation'
        elif entry.get('source') != contract['source']:
            reason = 'different_source'
        elif any(entry.get(field) != contract[field] for field in ('requirement', 'scope', 'method', 'fps')):
            reason = 'different_requirement_scope_method_or_timebase'
        elif not entry.get('evidence') or not all(artifact_current(a, root) for a in entry['evidence']):
            reason = 'missing_or_stale_review_artifact'
        if reason:
            ignored.append({'entry': i, 'reason': reason})
            continue
        reviewed = frames(entry['frames'], count)
        # Missing/occluded/unknown channels are not in this explicit reviewed list.
        for channel in set(entry.get('channels', [])) & set(channels):
            covered[channel].update(reviewed & required)
    missing = {c: sorted(required - seen) for c, seen in covered.items()}
    complete = source_current and all(not gap for gap in missing.values())
    return {'version': 1, 'complete': complete, 'source_current': source_current,
        'scope': contract['scope'], 'interval_mode': contract['interval_mode'],
        'missing_frames_by_channel': missing, 'ignored_entries': ignored,
        'limitation': 'Coverage attests recorded review scope only; it does not verify observation truth or physical contact.'}


def compose(raw_verdict, coverage):
    if raw_verdict not in VERDICTS:
        raise ValueError('Invalid semantic verdict')
    # Partial review may establish a counterexample; it cannot establish full support.
    effective = raw_verdict
    reason = 'Raw advisory retained; no acceptance implied.'
    if not coverage['source_current']:
        effective = 'unknown'
        reason = 'Source changed; raw verdict retained for history only.'
    elif raw_verdict == 'supported' and not coverage['complete']:
        effective = 'unknown'
        reason = 'Support withheld because required review coverage is incomplete.'
    return {'raw_verdict': raw_verdict, 'effective_verdict': effective, 'reason': reason,
        'coverage': coverage, 'advisory_only': True, 'review_status': 'needs_review',
        'gpu_dispatch': False, 'asset_accepted': False}


def evaluate(document, root):
    return compose(document['raw_verdict'], assess_coverage(document['contract'], document['reviews'], root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    args = parser.parse_args()
    document = json.loads(args.input.read_text())
    result = evaluate(document, args.root)
    result['input_sha256'] = file_hash(args.input)
    # Preserve old evaluations instead of overwriting their history.
    with args.output.open('x') as handle:
        handle.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
