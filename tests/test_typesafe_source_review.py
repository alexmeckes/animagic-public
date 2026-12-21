from copy import deepcopy
import json
import pytest
from experiments import typesafe_source_review as pilot


def cases():
    return json.loads(pilot.FIXTURE.read_text())['cases']


def reply(request, selections=None):
    selections = selections or {'action': 'bow', 'playback': 'hold', 'consistency': 'supported'}
    return {'model': 'jev-latest', 'answers': {k: {'type': 'choice', 'choice': selections[k],
        'confidence': 1., 'probabilities': {opt: float(opt == selections[k]) for opt in q['criteria']}}
        for k, q in request['questions'].items()}, 'usage': {'input_tokens': 10, 'output_tokens': 3}}


def test_labels_paths_decisions_never_sent():
    case = cases()[0]
    request = pilot.request_for(case)
    assert set(request['state']) == {'intent', 'observations', 'limitations', 'requirement'}
    assert 'expected' not in json.dumps(request)
    assert case['sources'][0]['path'] not in json.dumps(request)
    assert 'support contract fails' not in json.dumps(request)
    assert 'gpu_decision' not in json.dumps(request)


def test_fixtures_and_local_sources_valid():
    for case in cases():
        pilot.request_for(case)


def test_stale_or_tampered_source_fails():
    case = cases()[0]
    case['sources'][0]['sha256'] = 'old'
    with pytest.raises(ValueError): pilot.request_for(case)
    case = cases()[0]
    case['sources'][0]['excerpts'] = ['invented source text']
    with pytest.raises(ValueError): pilot.request_for(case)


@pytest.mark.parametrize('mutation', ['missing', 'nan', 'bool', 'sum', 'unknown', 'nonmax'])
def test_bad_responses_cannot_supply_advice(mutation):
    request = pilot.request_for(cases()[0]); raw = reply(request)
    a = raw['answers']['action']
    if mutation == 'missing': raw['answers'].pop('playback')
    elif mutation == 'nan': a['confidence'] = float('nan')
    elif mutation == 'bool': a['confidence'] = True
    elif mutation == 'sum': a['probabilities']['bow'] = .3
    elif mutation == 'unknown': a['choice'] = 'launch_gpu'
    elif mutation == 'nonmax': a['choice'] = 'jump'
    with pytest.raises(ValueError): pilot.validate(raw, request)


def test_action_requirements_do_not_impose_walk_on_bow_or_fall():
    assert 'hind_support' in pilot.checklist('bow', 'hold')
    assert 'flight' not in pilot.checklist('bow', 'hold')
    assert 'flight' in pilot.checklist('jump', 'hold')
    assert 'hind_support' not in pilot.checklist('jump', 'hold')
    assert 'end_hold' not in pilot.checklist('fall', 'terminal')
    assert 'loop_seam' in pilot.checklist('gait', 'loop')


def test_supported_focus_never_accepts_source_or_dispatches(tmp_path):
    case = cases()[1]; request = pilot.request_for(case)
    class Client:
        def post(self, *args, **kwargs):
            class Response:
                status_code = 200
                def json(self): return reply(request)
            return Response()
    record = pilot.evaluate(case, request, tmp_path, Client(), 'not-a-real-secret')
    a = record['advisory']
    assert record['status'] == 'evaluated'
    assert a['review_status'] == 'needs_review'
    assert not a['gpu_dispatch'] and not a['asset_accepted']
    assert set(a['unchecked_requirements']) == {'bow_shape', 'stand_return', 'end_hold'}
    assert 'not-a-real-secret' not in json.dumps(record)


def test_unknown_contract_and_inapplicable_focus_stay_unresolved():
    advice = pilot.advisory({'action': 'unknown', 'playback': 'unknown'}, 'hind_support')
    assert advice['suggested_checks'] == [] and not advice['focus_applicable']
    assert advice['review_status'] == 'needs_review'


def test_error_is_not_retried_and_does_not_leak_auth(tmp_path):
    class Client:
        calls = 0
        def post(self, *args, **kwargs):
            self.calls += 1
            raise TimeoutError('secret must not be persisted')
    client = Client(); case = cases()[0]
    record = pilot.evaluate(case, pilot.request_for(case), tmp_path, client, 'secret')
    assert client.calls == 1 and record['status'] == 'invalid_or_unavailable'
    assert 'secret' not in json.dumps(record)


def test_summary_separates_historical_and_synthetic_and_false_support():
    record = {'id': 'example', 'status': 'evaluated', 'kind': 'constructed',
        'expected': {'action': 'bow', 'playback': 'hold', 'consistency': 'unknown'},
        'typesafe': {'action': 'bow', 'playback': 'hold', 'consistency': 'supported'},
        'rule': {'action': 'bow', 'playback': 'hold', 'consistency': 'unknown'},
        'response': {'usage': {}}, 'latency_seconds': .1}
    report = pilot.summarize([record])
    assert report['metrics']['historical']['n'] == 0
    assert report['metrics']['constructed']['typesafe']['false_support'] == 1
    assert report['metrics']['all']['rule']['consistency'] == 1
