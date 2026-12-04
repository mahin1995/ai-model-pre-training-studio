import json

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

RUN = '20261204T150000Z'
SYSTEM = {'role': 'system', 'content': 'Answer from the source.'}


@pytest.fixture
def studio(test_database, tmp_path, monkeypatch):
    monkeypatch.setenv('STUDIO_DATA_DIR', str(tmp_path / 'data'))
    with TestClient(create_app(test_database, enable_worker=False)) as client:
        yield client


def make_run(root, run=RUN, models=('owner/alpha', 'owner/beta')):
    folder = root / 'assessments' / 'bakeoff' / run
    folder.mkdir(parents=True)
    items = [{'id': 'dev-001', 'kind': 'answered', 'clause': '7.5.1', 'sourceLabel': 'OM-A 7.5.1', 'family': 'omA-7.5',
              'question': 'হোম বেস কোনটি?', 'expected': 'HSIA, Dhaka', 'facts': ['hsia'],
              'messages': [SYSTEM, {'role': 'user', 'content': 'SOURCE (OM-A 7.5.1):\n### 7.5.1 Home Base\nHSIA, Dhaka.\n\nQUESTION: হোম বেস কোনটি?'}]},
             {'id': 'dev-002', 'kind': 'insufficient', 'clause': '7.5.1', 'sourceLabel': 'OM-A 7.5.1', 'family': 'omA-7.5',
              'question': 'Monthly limit?', 'expected': 'Not in excerpt', 'facts': [],
              'messages': [SYSTEM, {'role': 'user', 'content': 'SOURCE (OM-A 7.5.1):\nHSIA, Dhaka.\n\nQUESTION: Monthly limit?'}]}]
    (folder / 'prompt-set.json').write_text(json.dumps({'name': 'dev', 'version': 1, 'items': items,
                                                        'insufficientReply': 'উত্তর নেই', 'provenance': {'reviewStatus': 'pending'}}))
    report = {'promptSet': {'name': 'dev', 'version': 1, 'sha256': 'x', 'items': 2}, 'maxNewTokens': 384,
              'models': [{'repoId': m, 'revision': 'a' * 40, 'metrics': {'allFactsRate': 0.5}} for m in models]
                        + [{'repoId': 'owner/broken', 'revision': 'b' * 40, 'error': 'OutOfMemoryError'}]}
    (folder / 'report.json').write_text(json.dumps(report))
    for repo in models:
        name = folder / repo.split('/')[1]
        name.mkdir()
        (name / 'outputs.jsonl').write_text(''.join(json.dumps({'id': i['id'], 'output': f'{repo} answer', 'outputTokens': 5,
                                                                 'hitLimit': False, 'seconds': 0.2}) + '\n' for i in items))
        (name / 'scores.json').write_text(json.dumps([{'id': 'dev-001', 'cited': True}, {'id': 'dev-002', 'correctAbstain': False}]))
    return folder


def test_lists_and_reads_runs_with_excerpts_and_outputs(studio):
    assert studio.get('/api/bakeoffs').json() == []
    make_run(studio.app.state.data_root)
    (studio.app.state.data_root / 'assessments' / 'bakeoff' / 'not-a-run').mkdir()
    runs = studio.get('/api/bakeoffs').json()
    assert [r['id'] for r in runs] == [RUN] and runs[0]['models'][2]['error'] == 'OutOfMemoryError'
    detail = studio.get(f'/api/bakeoffs/{RUN}').json()
    assert detail['items'][0]['excerpt'] == '### 7.5.1 Home Base\nHSIA, Dhaka.'
    assert detail['outputs']['owner/beta']['dev-001']['output'] == 'owner/beta answer'
    assert detail['outputs']['owner/alpha']['dev-002']['scores'] == {'id': 'dev-002', 'correctAbstain': False}
    assert 'owner/broken' not in detail['outputs'] and detail['reviews'] == {}
    assert detail['promptSet']['provenance'] == {'reviewStatus': 'pending'}


def test_reviews_persist_update_and_summarize(studio):
    folder = make_run(studio.app.state.data_root)
    url = f'/api/bakeoffs/{RUN}/reviews'
    first = studio.put(url, json={'repoId': 'owner/alpha', 'itemId': 'dev-001', 'correct': 'yes', 'clauseSupported': 'yes', 'banglaQuality': 4})
    assert first.status_code == 200 and first.json()['summary']['correctRate'] == 1.0
    studio.put(url, json={'repoId': 'owner/alpha', 'itemId': 'dev-002', 'correct': 'no', 'clauseSupported': 'no', 'notes': 'Guessed a number'})
    changed = studio.put(url, json={'repoId': 'owner/alpha', 'itemId': 'dev-001', 'correct': 'partial', 'banglaQuality': 2})
    summary = changed.json()['summary']
    assert summary == {'reviewed': 2, 'correct': 0, 'partial': 1, 'wrong': 1, 'correctRate': 0.0,
                       'unsupportedCitations': 1, 'meanBanglaQuality': 2.0}
    stored = json.loads((folder / 'reviews.json').read_text())
    assert stored['owner/alpha']['dev-002']['notes'] == 'Guessed a number' and not (folder / 'reviews.json.tmp').exists()
    detail = studio.get(f'/api/bakeoffs/{RUN}').json()
    assert detail['reviewSummary']['owner/alpha']['wrong'] == 1 and 'owner/beta' not in detail['reviewSummary']
    assert studio.get('/api/bakeoffs').json()[0]['models'][0]['review']['reviewed'] == 2


@pytest.mark.parametrize('body,status', [
    ({'repoId': 'owner/gamma', 'itemId': 'dev-001', 'correct': 'yes'}, 404),
    ({'repoId': 'owner/broken', 'itemId': 'dev-001', 'correct': 'yes'}, 404),
    ({'repoId': 'owner/alpha', 'itemId': 'dev-999', 'correct': 'yes'}, 404),
    ({'repoId': 'owner/alpha', 'itemId': 'dev-001', 'correct': 'maybe'}, 422),
    ({'repoId': 'owner/alpha', 'itemId': 'dev-001', 'banglaQuality': 6}, 422),
    ({'repoId': 'owner/alpha', 'itemId': 'dev-001', 'banglaQuality': '4'}, 422),
    ({'repoId': 'owner/alpha', 'itemId': 'dev-001', 'extra': True}, 422),
])
def test_invalid_reviews_are_rejected(studio, body, status):
    make_run(studio.app.state.data_root)
    assert studio.put(f'/api/bakeoffs/{RUN}/reviews', json=body).status_code == status


@pytest.mark.parametrize('run', ['..', '20261204T150000Z..', 'latest', '20261204T150001Z'])
def test_unknown_or_unsafe_run_ids_are_not_found(studio, run):
    make_run(studio.app.state.data_root)
    assert studio.get(f'/api/bakeoffs/{run}').status_code == 404
    assert studio.put(f'/api/bakeoffs/{run}/reviews', json={'repoId': 'owner/alpha', 'itemId': 'dev-001'}).status_code == 404


def test_missing_run_files_return_actionable_conflicts(studio):
    folder = make_run(studio.app.state.data_root)
    (folder / 'prompt-set.json').unlink()
    response = studio.get(f'/api/bakeoffs/{RUN}')
    assert response.status_code == 409 and 'prompt-set.json' in response.json()['detail']
