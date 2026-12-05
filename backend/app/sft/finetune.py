"""LoRA fine-tuning runs (Step 15 Phase E): queue, lineage, execution, checkpoints, resume.

The API process never imports Torch. Training runs in train_process inside the
fine-tuning runtime, in the GPU worker queue, one job at a time. The child writes
checkpoint folders; this module hashes and publishes them, keeps the latest two
and the best (lowest validation loss), and finally reloads the best checkpoint in a
fresh process to check that its logits match training.
"""
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from uuid import uuid4

import psycopg
from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from ..base_models import store as base_store
from ..datasets.storage import DatasetError, checksum, storage_path
from ..training.runtime import BACKEND, child_environment, finetune_python
from . import store as sft_store
from .template import SYSTEM_SHA256, TEMPLATE_VERSION

logger = logging.getLogger(__name__)
LEASE = '120 seconds'
# bf16 LoRA on a 12 GB GPU: bases over about 2.5B parameters need QLoRA, which is not installed.
MAX_BASE_BYTES = int(5.5 * 1024**3)
STOP_GRACE = 300  # Seconds a cancelled run may take to finish its step and save a checkpoint.
KEEP_LATEST = 2
DEFAULTS = {'loraRank': 16, 'loraAlpha': 32, 'loraDropout': 0.05, 'learningRate': 2e-4, 'warmupRatio': 0.04,
            'weightDecay': 0.0, 'microBatch': 2, 'effectiveBatch': 16, 'maxSequence': 1536, 'epochs': 3,
            'evalEvery': 4, 'samplePrompts': 2, 'sampleMaxTokens': 192, 'gradientCheckpointing': True, 'seed': 1234,
            'device': 'auto'}


class Interrupted(Exception):
    """Server shutdown. The run is failed and can be resumed from its last checkpoint."""


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)


def run_key(run_id) -> str:
    return f'finetune/runs/{run_id}'


def stamp(value):
    return value.isoformat() if value else None


def public_checkpoint(row, best_id=None) -> dict:
    return {'id': str(row['id']), 'step': row['step'], 'epoch': row['epoch'], 'trainLoss': row['train_loss'],
            'validationLoss': row['validation_loss'], 'best': row['id'] == best_id,
            'sizeBytes': sum(f['sizeBytes'] for f in row['manifest']['files'].values()),
            'createdAt': stamp(row['created_at'])}


def best_checkpoint(rows):
    """Selection uses validation loss only; checkpoints saved on cancel have none."""
    scored = [r for r in rows if r['validation_loss'] is not None]
    return min(scored, key=lambda r: (r['validation_loss'], r['step'])) if scored else None


def public(conn, row) -> dict:
    checkpoints = conn.execute('SELECT * FROM finetune_checkpoints WHERE run_id=%s ORDER BY step', (row['id'],)).fetchall()
    best = best_checkpoint(checkpoints)
    return {'id': str(row['id']), 'name': row['name'], 'status': row['status'], 'baseModelId': str(row['base_model_id']),
            'sftVersionId': str(row['sft_version_id']), 'config': row['config'], 'configSha256': row['config_sha256'],
            'lineage': row['lineage'], 'progress': row['progress'], 'result': row['result'], 'error': row['error'],
            'attempts': row['attempts'], 'cancelRequested': row['cancel_requested'],
            'checkpoints': [public_checkpoint(c, best['id'] if best else None) for c in checkpoints],
            'createdAt': stamp(row['created_at']), 'startedAt': stamp(row['started_at']),
            'finishedAt': stamp(row['finished_at'])}


def find(conn, run_id, lock=False):
    row = conn.execute('SELECT * FROM finetune_runs WHERE id=%s' + (' FOR UPDATE' if lock else ''), (run_id,)).fetchone()
    if not row:
        raise LookupError
    return row


def files_manifest(folder: Path) -> dict:
    files = {}
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.is_symlink():
            raise DatasetError(f'Unexpected item in checkpoint {folder.name}: {path.name}')
        files[path.name] = {'sizeBytes': path.stat().st_size, 'sha256': checksum(path)}
    for required in ('adapter_model.safetensors', 'adapter_config.json', 'training_state.pt', 'probe.safetensors'):
        if required not in files:
            raise DatasetError(f'Checkpoint {folder.name} is missing {required}.')
    return files


def verify_checkpoint(root: Path, row) -> Path:
    folder = storage_path(root, row['storage_key'])
    expected = row['manifest']['files']
    try:
        if {p.name for p in folder.iterdir()} != set(expected):
            raise DatasetError(f"Checkpoint step {row['step']} files were added or removed.")
        for name, entry in expected.items():
            if checksum(folder / name) != entry['sha256']:
                raise DatasetError(f"Checkpoint step {row['step']} changed after it was saved.")
    except OSError:
        raise DatasetError(f"Checkpoint step {row['step']} is missing.") from None
    return folder


# --- Creating runs -----------------------------------------------------------------------------------------

def create(conn, root: Path, name: str, base_model_id, sft_version_id, config: dict, init_from: dict | None) -> dict:
    """Validate references and queue a run. Lineage is fixed now and never changes."""
    config = {**DEFAULTS, **config}
    if config['effectiveBatch'] % config['microBatch']:
        raise DatasetError('The effective batch must be a multiple of the micro-batch.')
    if config['loraAlpha'] < config['loraRank'] / 2 or config['loraAlpha'] > config['loraRank'] * 4:
        raise DatasetError('Keep LoRA alpha between half and four times the rank (2× rank is usual).')
    base = base_store.find(conn, base_model_id)
    if base['license_status'] != 'confirmed':
        raise DatasetError(f"Confirm the license of {base['repo_id']} before fine-tuning it.")
    manifest = base['manifest']
    if manifest['totalBytes'] > MAX_BASE_BYTES:
        raise DatasetError(f"{base['repo_id']} is too large for bf16 LoRA on this GPU. Bases over about 2.5B "
                           'parameters need QLoRA, which is not installed. Choose a smaller base.')
    limit = manifest['architecture'].get('maxPositionEmbeddings')
    if limit and config['maxSequence'] > limit:
        raise DatasetError(f"{base['repo_id']} supports at most {limit} tokens per example.")
    version = conn.execute('SELECT * FROM sft_versions WHERE id=%s', (sft_version_id,)).fetchone()
    if not version:
        raise DatasetError('Dataset version not found.')
    if version['manifest'].get('templateVersion') != TEMPLATE_VERSION:
        raise DatasetError('That dataset version uses a different chat template version. Publish a new version.')
    initial = None
    if init_from:
        source = conn.execute('''SELECT c.*, r.base_model_id, r.config FROM finetune_checkpoints c
            JOIN finetune_runs r ON r.id = c.run_id WHERE c.run_id=%s AND c.step=%s''',
                              (init_from['runId'], init_from['step'])).fetchone()
        if not source:
            raise DatasetError('The starting checkpoint was not found (it may have been pruned or deleted).')
        if source['base_model_id'] != base['id']:
            raise DatasetError('The starting adapter was trained on a different base model.')
        if source['config']['loraRank'] != config['loraRank']:
            raise DatasetError('The starting adapter has a different LoRA rank.')
        initial = {'runId': str(source['run_id']), 'step': source['step'], 'checkpointId': str(source['id']),
                   'adapterSha256': source['manifest']['files']['adapter_model.safetensors']['sha256']}
    weights = {n: e['sha256'] for n, e in manifest['files'].items()}
    lineage = {'baseModel': {'id': str(base['id']), 'repoId': base['repo_id'], 'revision': base['revision'],
                             'filesSha256': hashlib.sha256(canonical(weights).encode()).hexdigest(),
                             'chatTemplateSha256': manifest['chatTemplateSha256']},
               'dataset': {'id': str(version['id']), 'version': version['version'],
                           'splits': {s: {'sha256': e['sha256'], 'examples': e['examples']}
                                      for s, e in version['manifest']['splits'].items()}},
               'templateVersion': TEMPLATE_VERSION, 'systemSha256': SYSTEM_SHA256, 'initAdapter': initial,
               'objective': 'sft-lora', 'loss': 'assistant-only, token-weighted over the effective batch',
               'targetModules': 'all-linear'}
    config_hash = hashlib.sha256(canonical({'config': config, 'lineage': lineage}).encode()).hexdigest()
    run_id = uuid4()
    try:
        with conn.transaction():
            return conn.execute('''INSERT INTO finetune_runs (id, name, status, base_model_id, sft_version_id, config,
                config_sha256, lineage, storage_key) VALUES (%s,%s,'queued',%s,%s,%s,%s,%s,%s) RETURNING *''',
                                (run_id, name.strip(), base['id'], version['id'], Jsonb(config), config_hash,
                                 Jsonb(lineage), run_key(run_id))).fetchone()
    except UniqueViolation:
        raise DatasetError('A fine-tuning run is already queued or running. Wait for it or cancel it.') from None


def cancel(conn, run_id) -> dict:
    with conn.transaction():
        row = find(conn, run_id, lock=True)
        if row['status'] == 'queued':
            return conn.execute("UPDATE finetune_runs SET status='cancelled', finished_at=now() WHERE id=%s RETURNING *",
                                (run_id,)).fetchone()
        if row['status'] != 'running':
            raise DatasetError('Only queued or running fine-tuning runs can be cancelled.')
        return conn.execute('UPDATE finetune_runs SET cancel_requested=true WHERE id=%s RETURNING *', (run_id,)).fetchone()


def resume(conn, run_id) -> dict:
    """Queue a cancelled or failed run again; it continues from its latest checkpoint."""
    try:
        with conn.transaction():
            row = find(conn, run_id, lock=True)
            if row['status'] not in ('cancelled', 'failed'):
                raise DatasetError('Only cancelled or failed runs can be resumed.')
            return conn.execute("""UPDATE finetune_runs SET status='queued', cancel_requested=false, error=NULL,
                finished_at=NULL, progress=%s WHERE id=%s RETURNING *""", (Jsonb({'stage': 'queued'}), run_id)).fetchone()
    except UniqueViolation:
        raise DatasetError('Another fine-tuning run is queued or running. Wait for it or cancel it.') from None


def delete(conn, root: Path, run_id):
    with conn.transaction():
        row = find(conn, run_id, lock=True)
        if row['status'] in ('queued', 'running'):
            raise DatasetError('Cancel the run before deleting it.')
        conn.execute('DELETE FROM finetune_runs WHERE id=%s', (run_id,))
    shutil.rmtree(storage_path(root, row['storage_key']), ignore_errors=True)


def claim(conn, worker_id):
    with conn.transaction():
        row = conn.execute("""SELECT * FROM finetune_runs WHERE status='queued' ORDER BY created_at, id
            FOR UPDATE SKIP LOCKED LIMIT 1""").fetchone()
        if row:
            row = conn.execute("""UPDATE finetune_runs SET status='running', worker_id=%s, attempts=attempts+1,
                started_at=COALESCE(started_at, now()), heartbeat_at=now(), progress=%s WHERE id=%s RETURNING *""",
                               (worker_id, Jsonb({'stage': 'starting'}), row['id'])).fetchone()
        return row


def recover(conn, root=None):
    conn.execute(f"""UPDATE finetune_runs SET status='failed', finished_at=now(),
        error='The run was interrupted (server stopped or restarted). Resume it to continue from the last checkpoint.'
        WHERE status='running' AND (heartbeat_at IS NULL OR heartbeat_at < now() - interval '{LEASE}')""")


# --- Metrics -----------------------------------------------------------------------------------------------

def read_events(path: Path, offset=0):
    """Return (events, new offset). A partly written last line is left for the next read."""
    if not path.exists():
        return [], offset
    with path.open('rb') as stream:
        stream.seek(offset)
        data = stream.read()
    end = data.rfind(b'\n') + 1
    events = []
    for line in data[:end].splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            continue
    return events, offset + end


def trim_events(path: Path, step: int):
    """On resume, drop events recorded after the checkpoint being resumed from."""
    events, _ = read_events(path)
    kept = [e for e in events if e.get('step', 0) <= step and e['type'] not in ('done', 'stopped')]
    path.write_text(''.join(json.dumps(e, ensure_ascii=False) + '\n' for e in kept), encoding='utf-8')


def metrics(root: Path, row, limit=2000) -> dict:
    events, _ = read_events(storage_path(root, row['storage_key']) / 'metrics.jsonl')
    train = [{k: e.get(k) for k in ('step', 'epoch', 'loss', 'learningRate', 'gradNorm', 'seconds', 'tokens')}
             for e in events if e['type'] == 'train']
    if len(train) > limit:
        stride = len(train) / limit
        train = [train[int(i * stride)] for i in range(limit)] + [train[-1]]
    evaluations = [{k: e.get(k) for k in ('step', 'epoch', 'validationLoss', 'samples')} for e in events if e['type'] == 'eval']
    start = next((e for e in reversed(events) if e['type'] == 'start'), None)
    return {'train': train, 'evaluations': evaluations, 'start': start}


# --- Execution ---------------------------------------------------------------------------------------------

def spawn(python: Path, module: str, *arguments) -> subprocess.Popen:
    return subprocess.Popen([str(python), '-m', module, *map(str, arguments)], cwd=BACKEND, env=child_environment(),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            start_new_session=os.name == 'posix')


def last_json(output: str) -> dict:
    for line in reversed((output or '').strip().splitlines()):
        try:
            value = json.loads(line)
            if isinstance(value, dict):
                return value
        except ValueError:
            continue
    return {}


def reload_check(python: Path, base: Path, checkpoint: Path, heartbeat) -> dict:
    from ..tokenizers.jobs import stop_child
    process = spawn(python, 'app.sft.reload_process', base, checkpoint)
    deadline = time.monotonic() + 1800
    try:
        while True:
            try:
                output, _ = process.communicate(timeout=1)
                break
            except subprocess.TimeoutExpired:
                heartbeat()
                if time.monotonic() > deadline:
                    raise DatasetError('The reload check took longer than 30 minutes.')
    finally:
        if process.poll() is None:
            stop_child(process)
    result = last_json(output)
    if process.returncode != 0 or 'passed' not in result:
        raise DatasetError('The reload check could not run: ' + result.get('error', 'no result'))
    return result


class Execution:
    def __init__(self, conn, root: Path, run: dict, stopping: threading.Event, python: Path):
        self.conn, self.root, self.run, self.stopping, self.python = conn, root, run, stopping, python
        self.folder = storage_path(root, run['storage_key'])
        self.progress = {'stage': 'starting'}
        self.started = time.monotonic()
        self.first_step = None

    def heartbeat(self, write_progress=True):
        if self.stopping.is_set():
            raise Interrupted()
        row = self.conn.execute('UPDATE finetune_runs SET heartbeat_at=now(), progress=%s WHERE id=%s RETURNING cancel_requested',
                                (Jsonb(self.progress), self.run['id'])).fetchone()
        if not row:
            raise DatasetError('The run no longer exists.')
        return row['cancel_requested']

    def checkpoints(self):
        return self.conn.execute('SELECT * FROM finetune_checkpoints WHERE run_id=%s ORDER BY step', (self.run['id'],)).fetchall()

    def publish(self, event):
        folder = self.folder / 'checkpoints' / event['folder']
        manifest = {'files': files_manifest(folder), 'step': event['step'], 'epoch': event['epoch'],
                    'trainLoss': event.get('trainLoss'), 'validationLoss': event.get('validationLoss')}
        for path in folder.iterdir():
            os.chmod(path, 0o444)
        key = f"{self.run['storage_key']}/checkpoints/{event['folder']}"
        self.conn.execute('DELETE FROM finetune_checkpoints WHERE run_id=%s AND step=%s', (self.run['id'], event['step']))
        self.conn.execute('''INSERT INTO finetune_checkpoints (id, run_id, step, epoch, train_loss, validation_loss,
            storage_key, manifest) VALUES (%s,%s,%s,%s,%s,%s,%s,%s)''',
                          (uuid4(), self.run['id'], event['step'], event['epoch'], event.get('trainLoss'),
                           event.get('validationLoss'), key, Jsonb(manifest)))
        self.prune()

    def prune(self):
        rows = self.checkpoints()
        best = best_checkpoint(rows)
        keep = {r['id'] for r in rows[-KEEP_LATEST:]} | ({best['id']} if best else set())
        for row in rows:
            if row['id'] not in keep:
                self.conn.execute('DELETE FROM finetune_checkpoints WHERE id=%s', (row['id'],))
                shutil.rmtree(storage_path(self.root, row['storage_key']), ignore_errors=True)

    def observe(self, event):
        kind = event['type']
        if kind == 'start':
            self.progress.update({'stage': 'training', 'step': event['step'], 'totalSteps': event['totalSteps'],
                                  'device': event['deviceName'], 'trainExamples': event['trainExamples'],
                                  'validationExamples': event['validationExamples']})
            self.first_step = (event['step'], time.monotonic())
        elif kind == 'train':
            self.progress.update({'step': event['step'], 'epoch': event['epoch'], 'trainLoss': event['loss'],
                                  'learningRate': event['learningRate'], 'peakCudaBytes': event.get('peakCudaBytes')})
            if self.first_step and event['step'] > self.first_step[0]:
                per_step = (time.monotonic() - self.first_step[1]) / (event['step'] - self.first_step[0])
                self.progress['secondsPerStep'] = round(per_step, 2)
                self.progress['etaSeconds'] = round(per_step * (self.progress['totalSteps'] - event['step']))
        elif kind == 'eval':
            self.progress['validationLoss'] = event['validationLoss']
        elif kind == 'checkpoint':
            self.publish(event)

    def prepare(self):
        """Verify inputs and choose where to start. Returns the child request."""
        self.progress = {'stage': 'verifying'}
        self.heartbeat()
        base_dir, _ = base_store.verified_model(self.conn, self.root, self.run['base_model_id'])
        self.heartbeat()
        version = self.conn.execute('SELECT * FROM sft_versions WHERE id=%s', (self.run['sft_version_id'],)).fetchone()
        dataset_dir = sft_store.verify_version(self.root, version)
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / 'checkpoints').mkdir(exist_ok=True)
        (self.folder / 'stop.request').unlink(missing_ok=True)
        config_file = self.folder / 'run.json'
        if not config_file.exists():
            config_file.write_text(json.dumps({'id': str(self.run['id']), 'name': self.run['name'], 'config': self.run['config'],
                                               'configSha256': self.run['config_sha256'], 'lineage': self.run['lineage']},
                                              ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        published = self.checkpoints()
        known = {Path(r['storage_key']).name for r in published}
        for folder in (self.folder / 'checkpoints').iterdir():
            if folder.name not in known:  # Unpublished or half-written checkpoints from an interrupted attempt.
                shutil.rmtree(folder, ignore_errors=True)
        request = {'modelDirectory': str(base_dir), 'datasetDirectory': str(dataset_dir), 'runDirectory': str(self.folder),
                   'config': self.run['config'], 'device': self.run['config'].get('device', 'auto')}
        latest = published[-1] if published else None
        if latest:
            request['resume'] = {'folder': str(verify_checkpoint(self.root, latest)), 'step': latest['step']}
            trim_events(self.folder / 'metrics.jsonl', latest['step'])
        else:
            (self.folder / 'metrics.jsonl').unlink(missing_ok=True)
            if initial := self.run['lineage'].get('initAdapter'):
                source = self.conn.execute('SELECT * FROM finetune_checkpoints WHERE id=%s', (initial['checkpointId'],)).fetchone()
                if not source:
                    raise DatasetError('The starting checkpoint was deleted. Start a new run.')
                folder = verify_checkpoint(self.root, source)
                if source['manifest']['files']['adapter_model.safetensors']['sha256'] != initial['adapterSha256']:
                    raise DatasetError('The starting adapter changed.')
                request['initAdapter'] = str(folder)
        (self.folder / 'request.json').write_text(json.dumps(request, indent=2) + '\n', encoding='utf-8')
        return base_dir

    def train(self, trainer):
        """Run the child to completion, stop or failure. Returns 'done' or 'stopped'."""
        from ..tokenizers.jobs import stop_child
        process = trainer(self.python, 'app.sft.train_process', self.folder / 'request.json')
        offset, stopping_since, finished = 0, None, None
        metrics_path = self.folder / 'metrics.jsonl'
        if metrics_path.exists():
            offset = metrics_path.stat().st_size
        try:
            while True:
                try:
                    output, _ = process.communicate(timeout=1)
                    exited = True
                except subprocess.TimeoutExpired:
                    output, exited = None, False
                events, offset = read_events(metrics_path, offset)
                for event in events:
                    self.observe(event)
                    if event['type'] in ('done', 'stopped'):
                        finished = event['type']
                if exited:
                    break
                if self.heartbeat() and stopping_since is None:
                    stopping_since = time.monotonic()
                    self.progress['stage'] = 'stopping'
                    (self.folder / 'stop.request').touch()
                if stopping_since is not None and time.monotonic() - stopping_since > STOP_GRACE:
                    stop_child(process)
        finally:
            if process.poll() is None:
                stop_child(process)
        if process.returncode != 0 or finished is None:
            if stopping_since is not None:
                return 'stopped'
            error = last_json(output).get('error')
            raise DatasetError(error or 'The training process stopped unexpectedly. Resume to continue from the last checkpoint.')
        return finished

    def finish(self, base_dir: Path, reloader):
        rows = self.checkpoints()
        best = best_checkpoint(rows)
        if not best:
            raise DatasetError('Training finished without a validated checkpoint.')
        self.progress = {**self.progress, 'stage': 'reload-check'}
        self.heartbeat()
        folder = verify_checkpoint(self.root, best)
        check = reloader(self.python, base_dir, folder, self.heartbeat)
        result = {'bestCheckpoint': public_checkpoint(best, best['id']), 'finalCheckpoint': public_checkpoint(rows[-1], best['id']),
                  'reloadCheck': check, 'totalSteps': self.progress.get('totalSteps'),
                  'trainMinutes': round((time.monotonic() - self.started) / 60, 1)}
        (self.folder / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        if not check['passed']:
            raise DatasetError(f"The reloaded adapter does not reproduce training logits (max difference "
                               f"{check['maxAbsDifference']}). Do not use this run; report it.")
        return result


def execute(conn, root: Path, run: dict, stopping: threading.Event, python: Path | None = None, trainer=spawn,
            reloader=reload_check):
    job = Execution(conn, root, run, stopping, python or finetune_python())
    try:
        base_dir = job.prepare()
        outcome = job.train(trainer)
        if outcome == 'stopped':
            conn.execute("UPDATE finetune_runs SET status='cancelled', progress=%s, finished_at=now() WHERE id=%s",
                         (Jsonb({**job.progress, 'stage': 'cancelled'}), run['id']))
            return
        result = job.finish(base_dir, reloader)
        conn.execute("""UPDATE finetune_runs SET status='completed', result=%s, progress=%s, heartbeat_at=now(),
            finished_at=now() WHERE id=%s""", (Jsonb(result), Jsonb({**job.progress, 'stage': 'done'}), run['id']))
    except Exception as exc:
        if isinstance(exc, Interrupted):
            detail = 'The server stopped during training. Resume to continue from the last checkpoint.'
        elif isinstance(exc, DatasetError):
            detail = str(exc)
        else:
            logger.exception('Fine-tuning run failed')
            detail = 'The run failed while reading or writing files. Check disk space, then resume.'
        try:
            conn.execute("UPDATE finetune_runs SET status='failed', error=%s, progress=%s, finished_at=now() WHERE id=%s",
                         (detail, Jsonb({**job.progress, 'stage': 'failed'}), run['id']))
        except psycopg.Error:
            logger.warning('Fine-tuning run lost its database connection; its lease will be recovered.')
