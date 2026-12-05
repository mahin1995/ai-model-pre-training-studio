"""LoRA fine-tuning runs (Step 15 Phase E): API validation, execution, checkpoints, cancel and resume.

A stand-in child process writes the same events and checkpoint folders as
app.sft.train_process, so these tests need no Torch. The real training process is
covered by backend/training_tests/test_sft_lora.py.
"""
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
import pytest
from fastapi.testclient import TestClient

from app.datasets.storage import checksum, storage_path
from app.main import create_app
from app.sft import finetune
from app.sft.template import TEMPLATE_VERSION

from test_base_model_jobs import confirmed
from test_base_models import imported

# Writes four steps (validation every two), honours stop.request and resume like train_process.
CHILD = r'''
import json, sys, time
from pathlib import Path
request = json.loads(Path(sys.argv[1]).read_text())
run = Path(request['runDirectory']); checkpoints = run / 'checkpoints'; checkpoints.mkdir(exist_ok=True)
mode = request['config'].get('mode', 'ok'); losses = {2: 0.5, 4: 0.9, 6: 0.8, 8: 0.7}
step = request.get('resume', {}).get('step', 0); saved = step; total = 8
events = open(run / 'metrics.jsonl', 'a')
def emit(kind, **values):
    events.write(json.dumps({'type': kind, **values}) + '\n'); events.flush()
def save(validation):
    global saved
    folder = checkpoints / f'.tmp-step-{step:06d}'; folder.mkdir()
    for name in ('adapter_model.safetensors', 'adapter_config.json', 'training_state.pt', 'probe.safetensors', 'trainer.json'):
        (folder / name).write_text(f'{name} {step}')
    folder.rename(checkpoints / f'step-{step:06d}'); saved = step
    emit('checkpoint', step=step, epoch=step / 4, trainLoss=1.0 / step, validationLoss=validation, folder=f'step-{step:06d}')
emit('start', step=step, totalSteps=total, stepsPerEpoch=4, trainExamples=6, validationExamples=2, deviceName='CPU',
     resumed='resume' in request, initAdapter=request.get('initAdapter'))
while step < total:
    if (run / 'stop.request').exists():
        if step > saved:
            save(None)
        emit('stopped', step=step); sys.exit(0)
    if mode == 'crash' and step == 3:
        print(json.dumps({'error': 'The GPU ran out of memory. Lower the micro-batch.'})); sys.exit(1)
    time.sleep(float(request['config'].get('delay', 0)))
    step += 1
    emit('train', step=step, epoch=step / 4, loss=1.0 / step, learningRate=1e-4)
    if step % 2 == 0:
        emit('eval', step=step, epoch=step / 4, validationLoss=losses[step], samples=[])
        save(losses[step])
emit('done', step=step)
'''


def child(python, module, request_path):
    return subprocess.Popen([sys.executable, '-c', CHILD, str(request_path)], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, start_new_session=True)


def passing_reload(python, base, checkpoint, heartbeat):
    return {'passed': True, 'maxAbsDifference': 0.0, 'argmaxMatches': True, 'checked': Path(checkpoint).name}


@pytest.fixture
def studio(test_database, tmp_path, monkeypatch):
    monkeypatch.setenv('STUDIO_DATA_DIR', str(tmp_path / 'data'))
    with TestClient(create_app(test_database, enable_worker=False)) as client:
        client.app.state.database_url = test_database

        def clean():
            with client.app.state.pool.connection() as conn:
                for table in ('finetune_runs', 'sft_versions', 'base_model_jobs', 'base_models'):
                    conn.execute(f'DELETE FROM {table}')  # Never leave queued runs for later workers.
        clean()
        yield client
        clean()


def published_version(client, train=6, validation=2, template=TEMPLATE_VERSION):
    version_id = uuid4()
    key = f'sft/versions/{version_id}'
    folder = storage_path(client.app.state.data_root, key)
    folder.mkdir(parents=True)
    splits = {}
    for split, count in (('train', train), ('validation', validation), ('test', 0)):
        rows = [{'id': f'{split}-{i}', 'messages': [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'}]}
                for i in range(count)]
        (folder / f'{split}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        splits[split] = {'filename': f'{split}.jsonl', 'sha256': checksum(folder / f'{split}.jsonl'), 'examples': count}
    with client.app.state.pool.connection() as conn:
        number = conn.execute('SELECT COALESCE(MAX(version), 0) + 1 AS v FROM sft_versions').fetchone()['v']
        conn.execute('INSERT INTO sft_versions (id, version, storage_key, manifest) VALUES (%s,%s,%s,%s)',
                     (version_id, number, key, Jsonb({'templateVersion': template, 'splits': splits})))
    return str(version_id)


@pytest.fixture
def inputs(studio, tmp_path):
    base = confirmed(studio, tmp_path)
    return {'baseModelId': str(base['id']), 'sftVersionId': published_version(studio)}


def create(client, inputs, name='pilot', **config):
    return client.post('/api/finetune/runs', json={'name': name, **inputs, 'config': config})


def worker_connection(studio):
    return psycopg.connect(studio.app.state.database_url, autocommit=True, row_factory=dict_row)


def execute(studio, stopping=None, reloader=passing_reload):
    with worker_connection(studio) as conn:
        run = finetune.claim(conn, uuid4())
        assert run is not None
        finetune.execute(conn, studio.app.state.data_root, run, stopping or threading.Event(), python=Path('python'),
                         trainer=child, reloader=reloader)
    return studio.get(f"/api/finetune/runs/{run['id']}").json()


def test_run_requests_are_validated(studio, inputs):
    assert create(studio, inputs, loraRank=12).status_code == 422
    assert create(studio, inputs, learningRate=0.01).status_code == 422
    assert create(studio, inputs, extra=1).status_code == 422
    response = create(studio, inputs, microBatch=3, effectiveBatch=16)
    assert response.status_code == 422 and 'multiple of the micro-batch' in response.json()['detail']
    assert 'alpha' in create(studio, inputs, loraRank=16, loraAlpha=4).json()['detail']
    missing = create(studio, {**inputs, 'sftVersionId': str(uuid4())})
    assert missing.status_code == 422 and 'Dataset version not found' in missing.json()['detail']


def test_base_license_size_and_dataset_template_are_checked(studio, tmp_path, monkeypatch):
    unconfirmed = imported(studio, tmp_path, name='other', repo='owner/other')
    version = published_version(studio)
    response = create(studio, {'baseModelId': str(unconfirmed['id']), 'sftVersionId': version})
    assert response.status_code == 422 and 'Confirm the license' in response.json()['detail']
    base = confirmed(studio, tmp_path)
    old = published_version(studio, template='old-template')
    assert 'different chat template' in create(studio, {'baseModelId': str(base['id']), 'sftVersionId': old}).json()['detail']
    monkeypatch.setattr(finetune, 'MAX_BASE_BYTES', 1)
    assert 'QLoRA' in create(studio, {'baseModelId': str(base['id']), 'sftVersionId': version}).json()['detail']


def test_one_run_at_a_time_and_lineage_is_recorded(studio, inputs):
    response = create(studio, inputs)
    assert response.status_code == 201, response.text
    run = response.json()
    assert run['status'] == 'queued' and run['config']['loraRank'] == 16 and run['config']['effectiveBatch'] == 16
    lineage = run['lineage']
    assert lineage['objective'] == 'sft-lora' and lineage['templateVersion'] == TEMPLATE_VERSION
    assert lineage['baseModel']['revision'] == 'a' * 40 and len(lineage['baseModel']['filesSha256']) == 64
    assert lineage['dataset']['splits']['train']['examples'] == 6 and len(run['configSha256']) == 64
    assert create(studio, inputs, name='second').status_code == 409
    cancelled = studio.post(f"/api/finetune/runs/{run['id']}/cancel").json()
    assert cancelled['status'] == 'cancelled' and create(studio, inputs, name='second').status_code == 201


def test_a_run_publishes_hashed_checkpoints_keeps_best_and_latest_and_checks_reload(studio, inputs):
    run = create(studio, inputs).json()
    done = execute(studio)
    assert done['status'] == 'completed', done['error']
    # Validation losses 0.5, 0.9, 0.8, 0.7: step 2 is best; steps 6 and 8 are latest; step 4 is pruned.
    assert [c['step'] for c in done['checkpoints']] == [2, 6, 8]
    assert [c['best'] for c in done['checkpoints']] == [True, False, False]
    assert done['result']['bestCheckpoint']['step'] == 2 and done['result']['reloadCheck']['checked'] == 'step-000002'
    folder = storage_path(studio.app.state.data_root, f"finetune/runs/{run['id']}")
    assert not (folder / 'checkpoints' / 'step-000004').exists()
    with studio.app.state.pool.connection() as conn:
        row = conn.execute('SELECT * FROM finetune_checkpoints WHERE run_id=%s AND step=2', (run['id'],)).fetchone()
    assert finetune.verify_checkpoint(studio.app.state.data_root, row)
    assert json.loads((folder / 'run.json').read_text())['configSha256'] == run['configSha256']
    metrics = studio.get(f"/api/finetune/runs/{run['id']}/metrics").json()
    assert [p['step'] for p in metrics['train']] == list(range(1, 9)) and len(metrics['evaluations']) == 4
    assert done['progress']['stage'] == 'done' and done['progress']['step'] == 8


def test_cancel_saves_a_checkpoint_and_resume_continues_from_it(studio, inputs):
    run = create(studio, inputs, seed=1).json()
    with studio.app.state.pool.connection() as conn:  # The stand-in child reads its pace from the config.
        conn.execute("UPDATE finetune_runs SET config = config || '{\"delay\": 0.3}' WHERE id=%s", (run['id'],))
    worker = threading.Thread(target=execute, args=(studio,))
    worker.start()
    deadline = time.monotonic() + 30
    while (studio.get(f"/api/finetune/runs/{run['id']}").json()['progress'] or {}).get('step', 0) < 3:
        assert time.monotonic() < deadline
        time.sleep(0.1)
    assert studio.post(f"/api/finetune/runs/{run['id']}/cancel").json()['cancelRequested']
    worker.join(30)
    cancelled = studio.get(f"/api/finetune/runs/{run['id']}").json()
    assert cancelled['status'] == 'cancelled'
    stopped_at = cancelled['checkpoints'][-1]['step']
    assert stopped_at >= 3 and cancelled['checkpoints'][-1]['validationLoss'] is None  # Saved on stop, not validated.

    assert studio.post(f"/api/finetune/runs/{run['id']}/resume").json()['status'] == 'queued'
    done = execute(studio)
    assert done['status'] == 'completed' and done['attempts'] == 2
    folder = storage_path(studio.app.state.data_root, f"finetune/runs/{run['id']}")
    assert json.loads((folder / 'request.json').read_text())['resume']['step'] == stopped_at
    steps = [p['step'] for p in studio.get(f"/api/finetune/runs/{run['id']}/metrics").json()['train']]
    assert steps == list(range(1, 9))  # No duplicated steps after resuming.


def test_child_failures_are_reported_and_the_run_can_resume(studio, inputs):
    run = create(studio, inputs).json()
    with studio.app.state.pool.connection() as conn:
        conn.execute("UPDATE finetune_runs SET config = config || '{\"mode\": \"crash\"}' WHERE id=%s", (run['id'],))
    failed = execute(studio)
    assert failed['status'] == 'failed' and 'ran out of memory' in failed['error']
    assert [c['step'] for c in failed['checkpoints']] == [2]
    with studio.app.state.pool.connection() as conn:
        conn.execute("UPDATE finetune_runs SET config = config - 'mode' WHERE id=%s", (run['id'],))
    studio.post(f"/api/finetune/runs/{run['id']}/resume")
    assert execute(studio)['status'] == 'completed'


def test_a_failed_reload_check_fails_the_run(studio, inputs):
    create(studio, inputs)
    done = execute(studio, reloader=lambda *a: {'passed': False, 'maxAbsDifference': 3.2, 'argmaxMatches': False})
    assert done['status'] == 'failed' and 'does not reproduce' in done['error']


def test_tampered_checkpoints_are_refused_on_resume(studio, inputs):
    run = create(studio, inputs).json()
    with studio.app.state.pool.connection() as conn:
        conn.execute("UPDATE finetune_runs SET config = config || '{\"mode\": \"crash\"}' WHERE id=%s", (run['id'],))
    execute(studio)
    path = storage_path(studio.app.state.data_root, f"finetune/runs/{run['id']}/checkpoints/step-000002/adapter_model.safetensors")
    path.chmod(0o644)
    path.write_text('changed')
    studio.post(f"/api/finetune/runs/{run['id']}/resume")
    assert 'changed after it was saved' in execute(studio)['error']


def test_a_new_run_can_start_from_an_adapter_of_the_same_base(studio, inputs):
    first = create(studio, inputs).json()
    execute(studio)
    bad = studio.post('/api/finetune/runs', json={'name': 'next', **inputs, 'config': {'loraRank': 8, 'loraAlpha': 16},
                                                  'initFrom': {'runId': first['id'], 'step': 2}})
    assert bad.status_code == 422 and 'different LoRA rank' in bad.json()['detail']
    pruned = studio.post('/api/finetune/runs', json={'name': 'next', **inputs, 'initFrom': {'runId': first['id'], 'step': 4}})
    assert 'not found' in pruned.json()['detail']
    second = studio.post('/api/finetune/runs', json={'name': 'next', **inputs, 'initFrom': {'runId': first['id'], 'step': 2}})
    assert second.status_code == 201 and second.json()['lineage']['initAdapter']['step'] == 2
    execute(studio)
    folder = storage_path(studio.app.state.data_root, f"finetune/runs/{second.json()['id']}")
    assert json.loads((folder / 'request.json').read_text())['initAdapter'].endswith('step-000002')


def test_expired_leases_fail_and_deletion_rules(studio, inputs):
    run = create(studio, inputs).json()
    with worker_connection(studio) as conn:
        finetune.claim(conn, uuid4())
        conn.execute("UPDATE finetune_runs SET heartbeat_at = now() - interval '1 hour'")
        finetune.recover(conn)
    row = studio.get(f"/api/finetune/runs/{run['id']}").json()
    assert row['status'] == 'failed' and 'Resume' in row['error']
    blocked = studio.delete(f"/api/base-models/{inputs['baseModelId']}")
    assert blocked.status_code == 409 and 'Fine-tuning runs use this base model' in blocked.json()['detail']
    assert studio.delete(f"/api/finetune/runs/{run['id']}").status_code == 204
    assert studio.get(f"/api/finetune/runs/{run['id']}").status_code == 404
    assert studio.delete(f"/api/base-models/{inputs['baseModelId']}").status_code == 204
