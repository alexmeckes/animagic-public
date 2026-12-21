from copy import deepcopy
import json

import pytest

from experiments import typesafe_diagnostic_pilot as pilot


def fixture():
    return json.loads(pilot.FIXTURES.read_text())['cases'][0]


def response():
    return {'model': 'jev-latest', 'answers': {
        name: {'type': 'choice', 'choice': next(iter(q['criteria'])), 'confidence': 1.0,
               'probabilities': {v: float(i == 0) for i, v in enumerate(q['criteria'])}}
        for name, q in pilot.QUESTIONS.items()
    }}


def test_labels_and_report_paths_are_not_sent():
    case = fixture()
    case['expected'] = {'secret_gold_label': 'DO_NOT_TRANSMIT'}
    case['label_note'] = 'DO_NOT_TRANSMIT'
    request = pilot.request_for(case)
    serialized = json.dumps(request)
    assert 'DO_NOT_TRANSMIT' not in serialized
    assert case['sources'][0]['path'] not in serialized
    assert set(request['questions']['next_diagnostic']['criteria']) == set(pilot.ROUTES)


def test_changed_evidence_is_rejected():
    case = fixture()
    case['sources'][0]['sha256'] = 'outdated'
    with pytest.raises(ValueError, match='Evidence changed'):
        pilot.request_for(case)


@pytest.mark.parametrize('mutation', ['route', 'nan', 'missing', 'sum', 'nonmax'])
def test_unusable_service_answers_are_rejected(mutation):
    value = response()
    a = value['answers']['next_diagnostic']
    if mutation == 'route':
        a['choice'] = 'accept_and_run_gpu'
    elif mutation == 'nan':
        a['confidence'] = float('nan')
    elif mutation == 'missing':
        value['answers'].pop('upstream_mismatch')
    elif mutation == 'sum':
        a['probabilities'][a['choice']] = .2
    else:
        a['choice'] = list(pilot.ROUTES)[1]
    with pytest.raises(ValueError):
        pilot.validate_response(value)


def test_valid_answer_and_dry_run_are_advisory(tmp_path):
    pilot.validate_response(response())
    result = pilot.evaluate_case(fixture(), tmp_path)
    summary = pilot.summarize([result])
    assert result['advisory_only'] is True
    assert summary['live_evaluated'] == 0
    assert summary['typesafe_matches'] is None
    assert 'typesafe_choice' not in result


def test_service_failure_records_no_auth_or_error_body(tmp_path):
    class Client:
        def post(self, *args, **kwargs):
            class Reply:
                status_code = 401
            return Reply()
    result = pilot.evaluate_case(fixture(), tmp_path, Client(), 'secret-key-marker')
    assert result['status'] == 'service_error'
    assert 'secret-key-marker' not in json.dumps(result)
    assert result['advisory_only'] is True


def test_all_fixtures_have_current_sources_and_valid_gold():
    for case in json.loads(pilot.FIXTURES.read_text())['cases']:
        pilot.request_for(case)
        assert set(case['expected']['next_diagnostic']) <= set(pilot.ROUTES)
        assert case['expected']['upstream_mismatch'] in pilot.UPSTREAM


def test_live_response_saved_and_scored_without_execution(tmp_path):
    class Client:
        def post(self, url, **kwargs):
            assert url == 'https://api.typesafe.ai/v1/systemone'
            assert 'expected' not in kwargs['json']
            class Reply:
                status_code = 200
                def json(self):
                    return response()
            return Reply()
    result = pilot.evaluate_case(fixture(), tmp_path, Client(), 'test-only')
    assert result['status'] == 'evaluated'
    assert result['response'] == response()
    assert result['typesafe_choice'] == 'inspect_source_recovery'
    assert pilot.summarize([result])['typesafe_matches'] == 0
    assert result['advisory_only'] is True
