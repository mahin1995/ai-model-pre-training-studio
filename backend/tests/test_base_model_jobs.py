"""UI-driven base-model imports and bake-offs (Step 15): job API, importer and bake-off runner."""
import hashlib
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import psycopg
from psycopg.rows import dict_row
import pytest
from fastapi.testclient import TestClient

from app.base_models import bakeoff, importer, jobs, store
from app.datasets.storage import DatasetError, storage_path
from app.main import create_app

from test_base_models import LICENSE, REVISION, imported, model_dir

SYSTEM = {'role': 'system', 'content': 'Answer from the source.'}


@pytest.fixture
def studio(test_database, tmp_path, monkeypatch):
    monkeypatch.setenv('STUDIO_DATA_DIR', str(tmp_path / 'data'))
    with TestClient(create_app(test_database, enable_worker=False)) as client:
        client.app.state.database_url = test_database
        with client.app.state.pool.connection() as conn:
            conn.execute('DELETE FROM base_model_jobs')
            conn.execute('DELETE FROM base_models')
        yield client
        with client.app.state.pool.connection() as conn:
            conn.execute('DELETE FROM base_model_jobs')  # Never leave queued work for later workers.


def prompt_set(root: Path, name='dev.json'):
    folder = root / 'prompt-sets'
    folder.mkdir(parents=True, exist_ok=True)
    items = [{'id': 'dev-001', 'kind': 'answered', 'clause': '7.5.1', 'sourceLabel': 'OM-A 7.5.1', 'family': 'f',
              'question': 'হোম বেস কোনটি?', 'expected': 'HSIA', 'facts': ['hsia'],
              'messages': [SYSTEM, {'role': 'user', 'content': 'SOURCE (OM-A 7.5.1):\nHSIA.\n\nQUESTION: হোম বেস কোনটি?'}]},
             {'id': 'dev-002', 'kind': 'insufficient', 'clause': '7.5.1', 'sourceLabel': 'OM-A 7.5.1', 'family': 'f',
              'question': 'Limit?', 'expected': 'none', 'facts': [],
              'messages': [SYSTEM, {'role': 'user', 'content': 'SOURCE (OM-A 7.5.1):\nHSIA.\n\nQUESTION: Limit?'}]}]
    (folder / name).write_text(json.dumps({'name': 'dev', 'version': 1, 'items': items, 'insufficientReply': 'উত্তর নেই'}),
                               encoding='utf-8')
    return name


def confirmed(client, tmp_path, **kwargs):
    row = imported(client, tmp_path, **kwargs)
    response = client.post(f"/api/base-models/{row['id']}/license", json={'acknowledged': True, 'usage': 'personal-study'})
    assert response.status_code == 200
    return row


def fake_generator(answer='HSIA [OM-A 7.5.1]', code=0):
    def generate(python, request_path, report, total, outputs):
        request = json.loads(request_path.read_text(encoding='utf-8'))
        report('generating', itemsDone=0, itemsTotal=total)
        with outputs.open('w', encoding='utf-8') as stream:
            for item in request['items']:
                stream.write(json.dumps({'id': item['id'], 'output': answer, 'outputTokens': 4, 'endedWithEos': True,
                                         'hitLimit': False, 'seconds': 0.1, 'removedThinking': False}) + '\n')
        (outputs.parent / 'summary.json').write_text(json.dumps({'device': 'cpu', 'tokensPerSecond': 10}))
        return code, 'RuntimeError: CUDA out of memory\n' if code else ''
    return generate


# --- Job API ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize('body', [{'repoId': 'owner/model', 'revision': 'main'}, {'repoId': '../x', 'revision': REVISION},
                                  {'repoId': 'owner/model'}, {'repoId': 'owner/model', 'revision': REVISION, 'extra': 1}])
def test_import_requests_are_validated(studio, body):
    assert studio.post('/api/base-model-jobs/imports', json=body).status_code == 422


def test_import_is_queued_once_and_rejected_when_already_imported(studio, tmp_path):
    body = {'repoId': 'owner/new', 'revision': REVISION}
    created = studio.post('/api/base-model-jobs/imports', json=body)
    assert created.status_code == 201 and created.json()['status'] == 'queued' and created.json()['request'] == body
    duplicate = studio.post('/api/base-model-jobs/imports', json=body)
    assert duplicate.status_code == 409 and 'already being imported' in duplicate.json()['detail']
    imported(studio, tmp_path)
    again = studio.post('/api/base-model-jobs/imports', json={'repoId': 'owner/model', 'revision': REVISION})
    assert again.status_code == 409 and 'already imported' in again.json()['detail']
    assert [j['id'] for j in studio.get('/api/base-model-jobs').json()] == [created.json()['id']]


def test_cancel_and_retry(studio):
    job = studio.post('/api/base-model-jobs/imports', json={'repoId': 'owner/new', 'revision': REVISION}).json()
    cancelled = studio.post(f"/api/base-model-jobs/{job['id']}/cancel")
    assert cancelled.status_code == 200 and cancelled.json()['status'] == 'cancelled'
    assert studio.post(f"/api/base-model-jobs/{job['id']}/cancel").status_code == 409
    retried = studio.post(f"/api/base-model-jobs/{job['id']}/retry")
    assert retried.status_code == 201 and retried.json()['status'] == 'queued' and retried.json()['id'] != job['id']
    assert studio.post(f"/api/base-model-jobs/{retried.json()['id']}/retry").status_code == 409
    with studio.app.state.pool.connection() as conn:
        conn.execute("UPDATE base_model_jobs SET status='running' WHERE id=%s", (retried.json()['id'],))
    running = studio.post(f"/api/base-model-jobs/{retried.json()['id']}/cancel").json()
    assert running['status'] == 'running' and running['cancelRequested'] is True
    assert studio.post('/api/base-model-jobs/00000000-0000-0000-0000-000000000000/cancel').status_code == 404


def test_bakeoff_requests_check_prompt_set_license_and_run(studio, tmp_path):
    root = studio.app.state.data_root
    name = prompt_set(root)
    pending = imported(studio, tmp_path)
    body = {'promptSet': name, 'modelIds': [str(pending['id'])]}
    response = studio.post('/api/base-model-jobs/bakeoffs', json=body)
    assert response.status_code == 409 and 'Confirm the license' in response.json()['detail']
    studio.post(f"/api/base-models/{pending['id']}/license", json={'acknowledged': True, 'usage': 'personal-study'})
    assert studio.post('/api/base-model-jobs/bakeoffs', json={**body, 'promptSet': 'missing.json'}).status_code == 404
    assert studio.post('/api/base-model-jobs/bakeoffs', json={**body, 'promptSet': '../x.json'}).status_code == 422
    assert studio.post('/api/base-model-jobs/bakeoffs', json={**body, 'runId': '20260101T000000Z'}).status_code == 404
    assert studio.post('/api/base-model-jobs/bakeoffs', json={**body, 'modelIds': [body['modelIds'][0]] * 2}).status_code == 422
    assert studio.post('/api/base-model-jobs/bakeoffs', json={**body, 'maxNewTokens': 5}).status_code == 422
    assert studio.post('/api/base-model-jobs/bakeoffs', json=body).status_code == 201
    assert studio.post('/api/base-model-jobs/bakeoffs', json=body).status_code == 409


def test_prompt_sets_are_listed(studio):
    root = studio.app.state.data_root
    prompt_set(root)
    (root / 'prompt-sets' / 'broken.json').write_text('{')
    listed = {p['file']: p for p in studio.get('/api/prompt-sets').json()}
    assert listed['dev.json']['items'] == 2 and listed['dev.json']['insufficient'] == 1
    assert 'error' in listed['broken.json']


def test_lookup_rejects_bad_ids_without_network(studio):
    assert studio.get('/api/base-model-lookup', params={'repoId': 'not a repo'}).status_code == 422


# --- Importer ---------------------------------------------------------------------------------------------

def upstream(files: dict):
    siblings = []
    for name, data in files.items():
        if name.endswith('.safetensors'):
            siblings.append(SimpleNamespace(rfilename=name, size=None, blob_id=None,
                                            lfs=SimpleNamespace(size=len(data), sha256=hashlib.sha256(data).hexdigest())))
        else:
            blob = hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
            siblings.append(SimpleNamespace(rfilename=name, size=len(data), blob_id=blob, lfs=None))
    return SimpleNamespace(sha=REVISION, gated=False, card_data=None, siblings=siblings)


def model_files(tmp_path):
    source = model_dir(tmp_path / 'upstream')
    return {p.name: p.read_bytes() for p in source.iterdir()}


def serving(files, fail_once=(), corrupt=()):
    failed = set()

    def fetch(url, part, size, on_bytes):
        name = url.rsplit('/', 1)[1]
        data = files[name][::-1] if name in corrupt else files[name]
        start = part.stat().st_size if part.exists() else 0
        if name in fail_once and name not in failed:
            failed.add(name)
            with part.open('ab') as stream:
                stream.write(data[start:start + 3])
            on_bytes(3)
            raise OSError('connection reset')
        with part.open('ab') as stream:
            stream.write(data[start:])
        on_bytes(len(data) - start)
    return fetch


def test_import_resumes_after_network_errors_and_registers(studio, tmp_path):
    files = model_files(tmp_path)
    stages = []
    with studio.app.state.pool.connection() as conn:
        row = importer.run_import(conn, studio.app.state.data_root, 'owner/model', REVISION, Path('python'),
                                  lambda stage, **p: stages.append((stage, p)), info=upstream(files),
                                  checker=lambda python, directory, heartbeat: {'loaded': True, 'device': 'cpu'},
                                  fetcher=serving(files, fail_once={'model.safetensors'}), wait=lambda s: None)
    assert row['repo_id'] == 'owner/model' and row['license_status'] == 'pending'
    assert any(s == 'waiting' for s, _ in stages) and stages[-1][0] == 'registering'
    assert not importer.staging_folder(studio.app.state.data_root, 'owner/model', REVISION).exists()
    final = [p for s, p in stages if s == 'downloading'][-1]
    assert final['doneBytes'] == final['totalBytes'] == sum(map(len, files.values()))


def test_import_rejects_files_that_do_not_match_upstream_hashes(studio, tmp_path):
    files = model_files(tmp_path)
    with studio.app.state.pool.connection() as conn, pytest.raises(DatasetError, match='does not match the hash'):
        importer.run_import(conn, studio.app.state.data_root, 'owner/model', REVISION, Path('python'), lambda *a, **k: None,
                            info=upstream(files), checker=lambda *a: {'loaded': True},
                            fetcher=serving(files, corrupt={'model.safetensors'}))
    staging = importer.staging_folder(studio.app.state.data_root, 'owner/model', REVISION)
    assert not (staging / 'model.safetensors').exists() and not (staging / 'model.safetensors.part').exists()
    with studio.app.state.pool.connection() as conn:
        assert conn.execute('SELECT count(*) AS n FROM base_models').fetchone()['n'] == 0


def test_failed_load_check_discards_the_download(studio, tmp_path):
    files = model_files(tmp_path)

    def checker(python, directory, heartbeat):
        raise DatasetError('Offline load check failed: broken')
    with studio.app.state.pool.connection() as conn, pytest.raises(DatasetError, match='load check'):
        importer.run_import(conn, studio.app.state.data_root, 'owner/model', REVISION, Path('python'), lambda *a, **k: None,
                            info=upstream(files), checker=checker, fetcher=serving(files))
    assert not importer.staging_folder(studio.app.state.data_root, 'owner/model', REVISION).exists()


def worker_connection(studio):
    """Workers use their own autocommit connection, like ImportWorker and DatasetWorker."""
    return psycopg.connect(studio.app.state.database_url, autocommit=True, row_factory=dict_row)


def run_job(studio, job, **options):
    with worker_connection(studio) as conn:
        claimed = jobs.claim(conn, job['kind'], jobs.uuid4())
        assert str(claimed['id']) == job['id']
        jobs.execute(conn, studio.app.state.data_root, claimed, threading.Event(), python=Path('python'), **options)
    return next(j for j in studio.get('/api/base-model-jobs').json() if j['id'] == job['id'])


def test_import_job_reports_progress_and_completes(studio, tmp_path, monkeypatch):
    files = model_files(tmp_path)
    monkeypatch.setattr(importer, 'model_info', lambda repo, revision=None: upstream(files))
    job = studio.post('/api/base-model-jobs/imports', json={'repoId': 'owner/model', 'revision': REVISION}).json()
    done = run_job(studio, job, checker=lambda *a: {'loaded': True, 'device': 'cpu'}, fetcher=serving(files))
    assert done['status'] == 'completed' and done['result']['repoId'] == 'owner/model'
    assert done['result']['licenseStatus'] == 'pending' and done['progress'] == {'stage': 'done'}


def test_cancelled_import_discards_partial_files_and_failure_keeps_them(studio, tmp_path, monkeypatch):
    files = model_files(tmp_path)
    monkeypatch.setattr(importer, 'model_info', lambda repo, revision=None: upstream(files))
    root = studio.app.state.data_root
    staging = importer.staging_folder(root, 'owner/model', REVISION)
    job = studio.post('/api/base-model-jobs/imports', json={'repoId': 'owner/model', 'revision': REVISION}).json()

    def offline(url, part, size, on_bytes):
        part.write_bytes(b'abc')
        raise OSError('offline')
    failed = run_job(studio, job, fetcher=offline, attempts=1)
    assert failed['status'] == 'failed' and 'Retry to resume' in failed['error'] and any(staging.iterdir())

    retried = studio.post(f"/api/base-model-jobs/{failed['id']}/retry").json()

    def cancel_midway(url, part, size, on_bytes):
        with studio.app.state.pool.connection() as conn:
            conn.execute('UPDATE base_model_jobs SET cancel_requested=true WHERE id=%s', (retried['id'],))
        on_bytes(1)
    cancelled = run_job(studio, retried, fetcher=cancel_midway)
    assert cancelled['status'] == 'cancelled' and not staging.exists()


def test_shutdown_fails_the_job_but_keeps_the_download(studio, tmp_path, monkeypatch):
    files = model_files(tmp_path)
    monkeypatch.setattr(importer, 'model_info', lambda repo, revision=None: upstream(files))
    job = studio.post('/api/base-model-jobs/imports', json={'repoId': 'owner/model', 'revision': REVISION}).json()
    stopping = threading.Event()

    def stop_midway(url, part, size, on_bytes):
        part.write_bytes(b'x')
        stopping.set()
        on_bytes(1)
    with worker_connection(studio) as conn:
        claimed = jobs.claim(conn, 'import', jobs.uuid4())
        jobs.execute(conn, studio.app.state.data_root, claimed, stopping, python=Path('python'), fetcher=stop_midway)
        row = conn.execute('SELECT * FROM base_model_jobs WHERE id=%s', (claimed['id'],)).fetchone()
    assert row['status'] == 'failed' and 'server stopped' in row['error']
    assert importer.staging_folder(studio.app.state.data_root, 'owner/model', REVISION).exists()


def test_expired_leases_are_recovered(studio):
    job = studio.post('/api/base-model-jobs/imports', json={'repoId': 'owner/new', 'revision': REVISION}).json()
    with studio.app.state.pool.connection() as conn:
        conn.execute("UPDATE base_model_jobs SET status='running', heartbeat_at=now() - interval '5 minutes' WHERE id=%s", (job['id'],))
        jobs.recover(conn, 'bakeoff')
        assert conn.execute('SELECT status FROM base_model_jobs WHERE id=%s', (job['id'],)).fetchone()['status'] == 'running'
        jobs.recover(conn, 'import')
        row = conn.execute('SELECT status, error FROM base_model_jobs WHERE id=%s', (job['id'],)).fetchone()
    assert row['status'] == 'failed' and 'Retry' in row['error']


# --- Bake-off runner --------------------------------------------------------------------------------------

def test_bakeoff_job_writes_a_reviewable_run(studio, tmp_path):
    root = studio.app.state.data_root
    name = prompt_set(root)
    row = confirmed(studio, tmp_path)
    job = studio.post('/api/base-model-jobs/bakeoffs', json={'promptSet': name, 'modelIds': [str(row['id'])]}).json()
    done = run_job(studio, job, generator=fake_generator())
    assert done['status'] == 'completed', done['error']
    run_id = done['result']['runId']
    assert done['result']['models'][0]['metrics']['citationRate'] == 1.0
    detail = studio.get(f'/api/bakeoffs/{run_id}').json()
    assert list(detail['outputs']) == ['owner/model'] and len(detail['items']) == 2
    assert (root / 'assessments' / 'bakeoff' / run_id / 'review-sheet.csv').is_file()


def test_adding_models_to_a_run_skips_done_models_and_checks_the_prompt_set(studio, tmp_path):
    root = studio.app.state.data_root
    name = prompt_set(root)
    first = confirmed(studio, tmp_path, name='a', repo='owner/alpha')
    second = confirmed(studio, tmp_path, name='b', repo='owner/beta')
    with studio.app.state.pool.connection() as conn:
        run_id = bakeoff.run_bakeoff(conn, root, name, [str(first['id'])], 384, Path('python'),
                                     generator=fake_generator())['runId']
        added = bakeoff.run_bakeoff(conn, root, name, [str(first['id']), str(second['id'])], 384, Path('python'),
                                    run_id=run_id, generator=fake_generator())
        assert added['skipped'] == ['owner/alpha'] and [m['repoId'] for m in added['models']] == ['owner/beta']
        with pytest.raises(DatasetError, match='different prompt set or token limit'):
            bakeoff.run_bakeoff(conn, root, name, [str(second['id'])], 200, Path('python'), run_id=run_id,
                                generator=fake_generator())
    report = json.loads((root / 'assessments' / 'bakeoff' / run_id / 'report.json').read_text())
    assert [m['repoId'] for m in report['models']] == ['owner/alpha', 'owner/beta']


def test_failed_generation_is_recorded_and_cancel_leaves_no_empty_run(studio, tmp_path):
    root = studio.app.state.data_root
    name = prompt_set(root)
    row = confirmed(studio, tmp_path)
    with studio.app.state.pool.connection() as conn:
        result = bakeoff.run_bakeoff(conn, root, name, [str(row['id'])], 384, Path('python'),
                                     generator=fake_generator(code=1))
        assert 'out of memory' in result['models'][0]['error']

        def cancelled(*args):
            raise importer.Cancelled()
        before = set((root / 'assessments' / 'bakeoff').iterdir())
        with pytest.raises(importer.Cancelled):
            bakeoff.run_bakeoff(conn, root, name, [str(row['id'])], 384, Path('python'), generator=cancelled)
        assert set((root / 'assessments' / 'bakeoff').iterdir()) == before


def test_tampered_model_files_stop_the_bakeoff(studio, tmp_path):
    root = studio.app.state.data_root
    name = prompt_set(root)
    row = confirmed(studio, tmp_path)
    (storage_path(root, row['storage_key']) / 'model.safetensors').write_bytes(b'changed')
    job = studio.post('/api/base-model-jobs/bakeoffs', json={'promptSet': name, 'modelIds': [str(row['id'])]}).json()
    done = run_job(studio, job, generator=fake_generator())
    assert done['status'] == 'failed' and done['error']


def test_two_processes_cannot_download_the_same_model(studio, tmp_path):
    import fcntl
    files = model_files(tmp_path)
    staging = importer.staging_folder(studio.app.state.data_root, 'owner/model', REVISION)
    staging.mkdir(parents=True)
    with (staging.parent / f'{staging.name}.lock').open('w') as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with studio.app.state.pool.connection() as conn, pytest.raises(DatasetError, match='already downloading'):
            importer.run_import(conn, studio.app.state.data_root, 'owner/model', REVISION, Path('python'), lambda *a, **k: None,
                                info=upstream(files), checker=lambda *a: {'loaded': True}, fetcher=serving(files))
