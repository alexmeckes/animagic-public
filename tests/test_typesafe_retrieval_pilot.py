from copy import deepcopy
import json
import pytest
from experiments import typesafe_retrieval_pilot as p


def data():
    return json.loads(p.FIXTURE.read_text())


def test_blind_input_does_not_contain_labels_or_source_paths():
    d = data()
    q = d['queries'][0]
    q['label_rationale'] = 'SECRET_GOLD'
    request, aliases, ranks = p.prepare(q, p.Search(d['cards']))
    text = json.dumps(request)
    assert 'SECRET_GOLD' not in text
    assert q['id'] not in request['state']
    assert all(c['source'] not in text for c in d['cards'])
    assert len(aliases) <= 12
    assert 'none' in request['questions']['prior']['criteria']


def test_search_and_aliases_are_deterministic_without_gold():
    d = data(); search = p.Search(d['cards']); q = d['queries'][0]
    first = p.prepare(q,search)
    q['relevant'] = ['none']
    assert p.prepare(q,search) == first


def test_both_baselines_find_literal_match_and_empty_query():
    s = p.Search([{'id':'a','text':'ankle export timestamp'}, {'id':'b','text':'material lighting texture'}])
    for method in ('bm25','tfidf'):
        assert s.rank('export timestamp',method)[0][0] == 'a'
        assert all(score == 0 for _,score in s.rank('',method))


def test_fixture_source_integrity():
    d = data(); p.verify(d)
    d['cards'][0]['source_sha256'] = 'stale'
    with pytest.raises(ValueError, match='Stale'):
        p.verify(d)


def test_paraphrased_source_card_rejected():
    d = data()
    d['cards'][0]['text'] = 'Invented conclusion'
    with pytest.raises(ValueError, match='exact'):
        p.verify(d)


@pytest.mark.parametrize('bad',['unknown','nan','bad_sum','wrong_peak'])
def test_invalid_answer_cannot_be_used(bad):
    d=data(); request,_,_=p.prepare(d['queries'][0],p.Search(d['cards']))
    options=request['questions']['prior']['criteria']
    a={'type':'choice','choice':'none','confidence':1.,'probabilities':{k:float(k=='none') for k in options}}
    if bad=='unknown': a['choice']='launch_gpu'
    if bad=='nan': a['confidence']=float('nan')
    if bad=='bad_sum': a['probabilities']['none']=.4
    if bad=='wrong_peak': a['choice']=next(iter(options))
    with pytest.raises(ValueError): p.validate({'model':'jev-latest','answers':{'prior':a}},request)


def test_no_live_results_not_reported_as_accuracy():
    summary = p.summarize([{'status':'prepared_not_run'}])
    assert summary['evaluated']==0
    assert summary['metrics']['positive']['n']==0
    assert summary['median_request_seconds'] is None


def test_candidate_coverage_ablation_changes_only_available_records():
    d=data(); search=p.Search(d['cards']); q=d['queries'][0]
    request,aliases,ranks=p.prepare(q,search,True)
    original,_,original_ranks=p.prepare(q,search)
    assert set(aliases.values()) == {c['id'] for c in d['cards']}
    assert request['questions']['prior']['instructions'] == original['questions']['prior']['instructions']
    assert request['state']['query'] == original['state']['query']
    assert ranks == original_ranks
