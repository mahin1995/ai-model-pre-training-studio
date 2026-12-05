"""Phase F (Step 15): adapters in bake-offs, ask, the once-only final test, and release packages.

Generation is replaced by a deterministic stand-in, so no Torch is needed. The
real generator with an adapter is covered by backend/training_tests/test_sft_lora.py.
"""
import json
from pathlib import Path
import threading
import zipfile
from uuid import uuid4

import pytest
from psycopg.types.json import Jsonb

from app.base_models import jobs
from app.datasets.storage import checksum, storage_path
from app.sft.template import TEMPLATE_VERSION, messages

from test_finetune_api import child, create, passing_reload, worker_connection, execute as train
from test_base_model_jobs import confirmed, prompt_set
from app.sft import finetune


def generator(suffix=''):
    def generate(python, request_path, report, total, outputs):
        request = json.loads(request_path.read_text(encoding='utf-8'))
        tuned = 'adapterDirectory' in request
        report('generating', itemsDone=0, itemsTotal=total)
        with outputs.open('w', encoding='utf-8') as stream:
            for item in request['items']:
                text = ('HSIA ঢাকা (Clause: 7.5.1)' if tuned else 'জানি না') + suffix
                stream.write(json.dumps({'id': item['id'], 'output': text, 'outputTokens': 5, 'endedWithEos': True,
                                         'hitLimit': False, 'seconds': 0.1, 'removedThinking': False}, ensure_ascii=False) + '\n')
        (outputs.parent / 'summary.json').write_text(json.dumps({
            'deviceName': 'CPU', 'tokensPerSecond': 10, 'adapter': tuned, 'passages': len(request.get('regressionPassages', [])),
            'generalBanglaBitsPerChar': 1.25 if tuned else 1.2}))
        return 0, ''
    return generate


@pytest.fixture
def studio(test_database, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import create_app
    monkeypatch.setenv('STUDIO_DATA_DIR', str(tmp_path / 'data'))
    with TestClient(create_app(test_database, enable_worker=False)) as client:
        client.app.state.database_url = test_database

        def clean():
            with client.app.state.pool.connection() as conn:
                for table in ('releases', 'final_tests', 'finetune_runs', 'sft_versions', 'base_model_jobs', 'base_models'):
                    conn.execute(f'DELETE FROM {table}')
        clean()
        yield client
        clean()


def record(split, index, kind='answered'):
    answer = 'হোম বেস HSIA ঢাকা (Clause: 7.5.1)' if kind == 'answered' else 'প্রদত্ত অংশে এই প্রশ্নের উত্তর নেই।'
    return {'id': f'{split}-{index}', 'split': split, 'kind': kind, 'family': f'F{split}', 'question': f'প্রশ্ন {index}?',
            'excerpt': '7.5.1 HSIA.', 'answer': answer, 'clauses': ['7.5.1'] if kind == 'answered' else [],
            'sourceLabel': 'OM-A 7.5.1', 'messages': messages('OM-A 7.5.1', '7.5.1 HSIA.', f'প্রশ্ন {index}?', answer)}


def version(client, test=2):
    version_id = uuid4()
    key = f'sft/versions/{version_id}'
    folder = storage_path(client.app.state.data_root, key)
    folder.mkdir(parents=True)
    splits = {}
    for split, count in (('train', 6), ('validation', 2), ('test', test)):
        rows = [record(split, i, 'insufficient' if i == 1 else 'answered') for i in range(count)]
        (folder / f'{split}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
        splits[split] = {'filename': f'{split}.jsonl', 'sha256': checksum(folder / f'{split}.jsonl'), 'examples': count}
    with client.app.state.pool.connection() as conn:
        number = conn.execute('SELECT COALESCE(MAX(version), 0) + 1 AS v FROM sft_versions').fetchone()['v']
        conn.execute('INSERT INTO sft_versions (id, version, storage_key, manifest) VALUES (%s,%s,%s,%s)',
                     (version_id, number, key, Jsonb({'templateVersion': TEMPLATE_VERSION, 'splits': splits})))
    return str(version_id)


@pytest.fixture
def trained(studio, tmp_path):
    """A confirmed base, a dataset version with a final-test split, and a completed LoRA run."""
    base = confirmed(studio, tmp_path)
    inputs = {'baseModelId': str(base['id']), 'sftVersionId': version(studio)}
    create(studio, inputs)
    run = train(studio)
    best = next(c for c in run['checkpoints'] if c['best'])
    return {**inputs, 'run': run, 'checkpointId': best['id'], 'step': best['step'], 'repoId': base['repo_id']}


def run_jobs(studio, gen=None):
    """Run every queued GPU job, like the worker does."""
    with worker_connection(studio) as conn:
        while job := jobs.claim_bakeoff(conn, uuid4()):
            jobs.execute(conn, studio.app.state.data_root, job, threading.Event(), python=Path('python'),
                         generator=gen or generator())
    return {j['id']: j for j in studio.get('/api/base-model-jobs').json()}


def key(trained):
    return f"{trained['repoId']}+lora-{trained['run']['id'][:8]}-s{trained['step']}"


def dev_bakeoff(studio, trained):
    name = prompt_set(studio.app.state.data_root)
    job = studio.post('/api/base-model-jobs/bakeoffs', json={'promptSet': name, 'modelIds': [trained['baseModelId']],
                                                             'adapterIds': [trained['checkpointId']], 'maxNewTokens': 64})
    assert job.status_code == 201, job.text
    done = run_jobs(studio)[job.json()['id']]
    assert done['status'] == 'completed', done['error']
    return done['result']['runId']


def test_adapters_join_bakeoffs_with_identical_prompts_and_a_regression_check(studio, trained):
    run_id = dev_bakeoff(studio, trained)
    run = studio.get(f'/api/bakeoffs/{run_id}').json()
    tuned = next(m for m in run['models'] if m['repoId'] == key(trained))
    assert tuned['baseRepoId'] == trained['repoId'] and tuned['adapter']['step'] == trained['step']
    assert tuned['runtime']['adapter'] and tuned['runtime']['passages'] == 10
    folder = studio.app.state.data_root / 'assessments' / 'bakeoff' / run_id
    requests = {p.parent.name: json.loads(p.read_text()) for p in folder.glob('*/request.json')}
    assert len(requests) == 2 and len({json.dumps(r['items']) for r in requests.values()}) == 1  # Same prompts.
    comparison = studio.get(f'/api/evaluation-runs/{run_id}/comparison', params={'candidate': key(trained)}).json()
    rows = {r['measure']: r for r in comparison['rows']}
    assert comparison['baseline'] == trained['repoId'] and rows['citationRate']['better'] is True
    assert rows['generalBanglaBitsPerChar']['change'] == pytest.approx(0.05) and rows['generalBanglaBitsPerChar']['better'] is False
    assert comparison['primary']['measure'] == 'allFactsRate'  # Nothing reviewed yet.


def test_bakeoff_candidates_are_validated(studio, trained):
    name = prompt_set(studio.app.state.data_root)
    empty = studio.post('/api/base-model-jobs/bakeoffs', json={'promptSet': name, 'maxNewTokens': 64})
    assert empty.status_code == 422
    missing = studio.post('/api/base-model-jobs/bakeoffs', json={'promptSet': name, 'adapterIds': [str(uuid4())], 'maxNewTokens': 64})
    assert missing.status_code == 404 and 'checkpoint not found' in missing.json()['detail']


def test_ask_answers_with_a_base_or_a_checkpoint(studio, trained):
    body = {'sourceLabel': 'OM-A 7.5.1', 'excerpt': '7.5.1 HSIA.', 'question': 'হোম বেস কোথায়?', 'maxNewTokens': 64}
    assert studio.post('/api/finetune/ask', json=body).status_code == 422  # Neither candidate.
    both = studio.post('/api/finetune/ask', json={**body, 'baseModelId': trained['baseModelId'], 'checkpointId': trained['checkpointId']})
    assert both.status_code == 422
    base_job = studio.post('/api/finetune/ask', json={**body, 'baseModelId': trained['baseModelId']}).json()
    tuned_job = studio.post('/api/finetune/ask', json={**body, 'checkpointId': trained['checkpointId']}).json()
    finished = run_jobs(studio)
    assert finished[base_job['id']]['result']['output'] == 'জানি না'
    assert finished[tuned_job['id']]['result']['output'].startswith('HSIA') and finished[tuned_job['id']]['result']['model'] == key(trained)
    assert not (studio.app.state.data_root / 'assessments' / 'ask').exists() or not any((studio.app.state.data_root / 'assessments' / 'ask').iterdir())


def test_the_final_test_is_frozen_then_opened_once(studio, trained):
    body = {'sftVersionId': trained['sftVersionId'], 'baseModelId': trained['baseModelId'],
            'checkpointIds': [trained['checkpointId']], 'frozenBy': 'Mahin', 'confirm': False}
    assert studio.post('/api/finetune/final-tests', json=body).status_code == 422
    opened = studio.post('/api/finetune/final-tests', json={**body, 'confirm': True})
    assert opened.status_code == 201, opened.text
    protocol = opened.json()['finalTest']['protocol']
    assert protocol['thresholds']['allFactsRate'] == ['>=', 0.85] and protocol['promptSet']['items'] == 2
    again = studio.post('/api/finetune/final-tests', json={**body, 'confirm': True})
    assert again.status_code == 409 and 'only once' in again.json()['detail']
    job = run_jobs(studio)[opened.json()['job']['id']]
    assert job['status'] == 'completed', job['error']
    run = studio.get(f"/api/bakeoffs/{opened.json()['finalTest']['runId']}").json()
    assert run['promptSet']['name'] == 'final-test' and {m['repoId'] for m in run['models']} == {trained['repoId'], key(trained)}
    tuned = run['outputs'][key(trained)]['test-0']['scores']
    # Scored against the reviewed reference answer: two of its four words, and the clause, are present.
    assert tuned['cited'] and tuned['factRecall'] == 0.5 and not tuned['allFacts']
    listed = studio.get('/api/finetune/final-tests').json()
    assert listed['finalTests'][0]['frozenBy'] == 'Mahin'


def test_a_version_without_final_test_examples_cannot_be_opened(studio, trained):
    empty = version(studio, test=0)
    response = studio.post('/api/finetune/final-tests', json={'sftVersionId': empty, 'baseModelId': trained['baseModelId'],
                                                              'checkpointIds': [trained['checkpointId']], 'frozenBy': 'M', 'confirm': True})
    assert response.status_code == 409 and 'no final-test examples' in response.json()['detail']


def test_release_packages_restore_and_reproduce_their_samples(studio, trained):
    run_id = dev_bakeoff(studio, trained)
    other = dev_bakeoff_without_adapter(studio, trained)
    body = {'name': 'pilot adapter', 'checkpointId': trained['checkpointId'], 'evaluationRuns': [run_id],
            'limitations': 'Pilot only.', 'createdBy': 'Mahin'}
    refused = studio.post('/api/releases', json={**body, 'evaluationRuns': [other]})
    assert refused.status_code == 409 and 'does not include this checkpoint' in refused.json()['detail']
    created = studio.post('/api/releases', json=body)
    assert created.status_code == 201, created.text
    release_id = created.json()['release']['id']
    assert run_jobs(studio)[created.json()['job']['id']]['status'] == 'completed'
    ready = next(r for r in studio.get('/api/releases').json() if r['id'] == release_id)
    assert ready['status'] == 'ready' and ready['manifest']['comparisons'][0]['baseline'] == trained['repoId']
    files = set(ready['manifest']['files'])
    assert {'adapter/adapter_model.safetensors', 'tokenizer/config.json', 'tokenizer/tokenizer.json', 'base-model.json',
            'dataset.json', 'training.json', 'samples.json', 'README.md', f'evaluation/{run_id}/report.json',
            'evaluation/REPORT.md', 'evaluation/comparison.json'} <= files
    assert not any(name.endswith('.safetensors') and name.startswith('tokenizer/') for name in files)  # No base weights.
    report = studio.get(f'/api/releases/{release_id}/report').json()['markdown']
    assert 'Fine-tuning beat the zero-shot baseline on all key facts present' in report
    download = studio.get(f'/api/releases/{release_id}/download')
    assert download.status_code == 200 and zipfile.ZipFile(__import__('io').BytesIO(download.content)).testzip() is None

    check = studio.post(f'/api/releases/{release_id}/verify').json()
    assert run_jobs(studio)[check['id']]['status'] == 'completed'
    verified = next(r for r in studio.get('/api/releases').json() if r['id'] == release_id)['verification']
    assert verified['passed'] and verified['matched'] == 2

    changed = studio.post(f'/api/releases/{release_id}/verify').json()
    assert run_jobs(studio, generator(' extra'))[changed['id']]['status'] == 'completed'
    mismatch = next(r for r in studio.get('/api/releases').json() if r['id'] == release_id)['verification']
    assert not mismatch['passed'] and mismatch['matched'] == 0 and mismatch['mismatches'][0]['regenerated'].endswith('extra')

    zip_path = storage_path(studio.app.state.data_root, f'releases/{release_id}') / 'release.zip'
    zip_path.write_bytes(zip_path.read_bytes() + b'x')
    tampered = studio.post(f'/api/releases/{release_id}/verify').json()
    job = run_jobs(studio)[tampered['id']]
    assert job['status'] == 'failed' and 'changed after it was built' in job['error']
    assert studio.delete(f'/api/releases/{release_id}').status_code == 204
    assert not zip_path.parent.exists()


def dev_bakeoff_without_adapter(studio, trained):
    name = prompt_set(studio.app.state.data_root, 'other.json')
    job = studio.post('/api/base-model-jobs/bakeoffs', json={'promptSet': name, 'modelIds': [trained['baseModelId']], 'maxNewTokens': 64})
    return run_jobs(studio)[job.json()['id']]['result']['runId']


def test_releases_need_limitations_and_a_name(studio, trained):
    body = {'name': 'x', 'checkpointId': trained['checkpointId'], 'limitations': ' ', 'createdBy': 'M'}
    assert 'limitations' in studio.post('/api/releases', json=body).json()['detail']
    assert studio.post('/api/releases', json={**body, 'checkpointId': str(uuid4()), 'limitations': 'x'}).status_code == 404
