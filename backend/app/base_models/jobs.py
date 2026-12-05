"""Background jobs started from the Fine-tuning page (Step 15).

Imports are network-bound and run on their own worker thread, so a slow
download never blocks dataset, training or inference jobs. Bake-offs use the GPU
and run in the main worker queue, one job at a time with other GPU work.
"""
import logging
import shutil
import threading
import time
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from ..datasets.storage import DatasetError
from ..training.runtime import finetune_python
from . import bakeoff, importer, store
from ..sft import evaluation, release

logger = logging.getLogger(__name__)
IMPORT_LOCK = 734120503
LEASE = '120 seconds'
GPU_KINDS = ['bakeoff', 'ask', 'release', 'release-verify']  # Run in the main worker queue, one at a time.


class Interrupted(Exception):
    """Server shutdown. Not a DatasetError, so partial downloads are kept for Retry."""


def public(row) -> dict:
    stamp = lambda value: value.isoformat() if value else None  # noqa: E731
    return {'id': str(row['id']), 'kind': row['kind'], 'status': row['status'], 'request': row['request'],
            'progress': row['progress'], 'result': row['result'], 'error': row['error'],
            'cancelRequested': row['cancel_requested'], 'createdAt': stamp(row['created_at']),
            'startedAt': stamp(row['started_at']), 'finishedAt': stamp(row['finished_at'])}


def enqueue(conn, kind: str, request: dict) -> dict:
    try:
        with conn.transaction():
            return conn.execute("INSERT INTO base_model_jobs (id, kind, status, request) VALUES (%s,%s,'queued',%s) RETURNING *",
                                (uuid4(), kind, Jsonb(request))).fetchone()
    except UniqueViolation:
        raise DatasetError('This model is already being imported.' if kind == 'import'
                           else 'A bake-off is already queued or running. Wait for it to finish.') from None


def check_import(conn, repo_id: str, revision: str):
    store.check_reference(repo_id, revision)
    if conn.execute('SELECT 1 FROM base_models WHERE repo_id=%s AND revision=%s', (repo_id, revision)).fetchone():
        raise DatasetError('This model revision is already imported.')


def check_bakeoff(conn, root: Path, request: dict):
    if request.get('finalTestId'):  # A retry of the frozen final test.
        if not conn.execute('SELECT 1 FROM final_tests WHERE id=%s', (request['finalTestId'],)).fetchone():
            raise DatasetError('Final test not found.')
        return
    bakeoff.prompt_set_path(root, request['promptSet'])
    for model_id in request['modelIds']:
        row = store.find(conn, model_id)
        if row['license_status'] != 'confirmed':
            raise DatasetError(f"Confirm the license of {row['repo_id']} before using it in a bake-off.")
    bakeoff.resolve_candidates(conn, root, request['modelIds'], request.get('adapterIds', []))
    if run_id := request.get('runId'):
        if not bakeoff.RUN.fullmatch(run_id) or not (bakeoff.runs_folder(root) / run_id / 'report.json').is_file():
            raise DatasetError('Bake-off run not found.')


def cancel(conn, job_id) -> dict:
    with conn.transaction():
        row = conn.execute('SELECT * FROM base_model_jobs WHERE id=%s FOR UPDATE', (job_id,)).fetchone()
        if not row:
            raise LookupError
        if row['status'] == 'queued':
            return conn.execute("UPDATE base_model_jobs SET status='cancelled', finished_at=now() WHERE id=%s RETURNING *",
                                (job_id,)).fetchone()
        if row['status'] != 'running':
            raise DatasetError('Only queued or running jobs can be cancelled.')
        return conn.execute('UPDATE base_model_jobs SET cancel_requested=true WHERE id=%s RETURNING *', (job_id,)).fetchone()


def retry(conn, root: Path, job_id) -> dict:
    row = conn.execute('SELECT * FROM base_model_jobs WHERE id=%s', (job_id,)).fetchone()
    if not row:
        raise LookupError
    if row['status'] not in ('failed', 'cancelled'):
        raise DatasetError('Only failed or cancelled jobs can be retried.')
    request = row['request']
    if row['kind'] == 'import':
        check_import(conn, request['repoId'], request['revision'])
    elif row['kind'] == 'bakeoff':
        check_bakeoff(conn, root, request)
    elif row['kind'] == 'ask':
        evaluation.check_ask(conn, root, request)
    else:
        release = conn.execute('SELECT * FROM releases WHERE id=%s', (request['releaseId'],)).fetchone()
        if not release:
            raise DatasetError('The release was deleted.')
        if row['kind'] == 'release':
            conn.execute("UPDATE releases SET status='building', error=NULL WHERE id=%s", (release['id'],))
    return enqueue(conn, row['kind'], request)


def claim(conn, kind, worker_id):
    kinds = [kind] if isinstance(kind, str) else list(kind)
    with conn.transaction():
        row = conn.execute("""SELECT * FROM base_model_jobs WHERE kind = ANY(%s) AND status='queued'
            ORDER BY created_at, id FOR UPDATE SKIP LOCKED LIMIT 1""", (kinds,)).fetchone()
        if row:
            row = conn.execute("""UPDATE base_model_jobs SET status='running', worker_id=%s, started_at=now(),
                heartbeat_at=now(), progress=%s WHERE id=%s RETURNING *""",
                               (worker_id, Jsonb({'stage': 'starting'}), row['id'])).fetchone()
        return row


def recover(conn, kind):
    """Fail jobs whose worker stopped heartbeating. Partial downloads stay, so Retry resumes them."""
    kinds = [kind] if isinstance(kind, str) else list(kind)
    failed = conn.execute(f"""UPDATE base_model_jobs SET status='failed', finished_at=now(),
        error='The job was interrupted (server stopped or restarted). Retry to continue.'
        WHERE kind = ANY(%s) AND status='running' AND (heartbeat_at IS NULL OR heartbeat_at < now() - interval '{LEASE}')
        RETURNING kind, request""", (kinds,)).fetchall()
    for job in failed:
        if job['kind'] == 'release':
            conn.execute("UPDATE releases SET status='failed', error='The build was interrupted. Retry it.' WHERE id=%s",
                         (job['request']['releaseId'],))


class Reporter:
    """Throttled progress writer that also delivers cancellation and shutdown."""

    def __init__(self, conn, job_id, stopping: threading.Event, interval=1.0):
        self.conn, self.job_id, self.stopping, self.interval = conn, job_id, stopping, interval
        self.last, self.stage, self.samples = 0.0, None, []

    def __call__(self, stage, **progress):
        if self.stopping.is_set():
            raise Interrupted()
        now = time.monotonic()
        if stage == self.stage and now - self.last < self.interval:
            return
        if 'doneBytes' in progress:  # Speed over the last 20 seconds.
            self.samples = [s for s in self.samples if now - s[0] <= 20] + [(now, progress['doneBytes'])]
            first = self.samples[0]
            if now - first[0] >= 2:
                progress['bytesPerSecond'] = max(0, round((progress['doneBytes'] - first[1]) / (now - first[0])))
        row = self.conn.execute("""UPDATE base_model_jobs SET progress=%s, heartbeat_at=now()
            WHERE id=%s RETURNING cancel_requested""", (Jsonb({'stage': stage, **progress}), self.job_id)).fetchone()
        if not row:
            raise DatasetError('The job no longer exists.')
        if row['cancel_requested']:
            raise importer.Cancelled()
        self.last, self.stage = now, stage


def execute(conn, root: Path, job: dict, stopping: threading.Event, python: Path | None = None, **options):
    report = Reporter(conn, job['id'], stopping)
    request = job['request']
    python = python or finetune_python()
    try:
        if job['kind'] == 'import':
            row = importer.run_import(conn, root, request['repoId'], request['revision'], python, report, **options)
            result = store.public(row)
        elif job['kind'] == 'bakeoff' and request.get('finalTestId'):
            result = evaluation.run_final_test(conn, root, request, python, report, options.get('generator'))
        elif job['kind'] == 'bakeoff':
            result = bakeoff.run_bakeoff(conn, root, request['promptSet'], request['modelIds'], request['maxNewTokens'],
                                         python, report, run_id=request.get('runId'),
                                         adapter_ids=request.get('adapterIds', []), **options)
        elif job['kind'] == 'ask':
            result = evaluation.ask(conn, root, job['id'], request, python, report, options.get('generator'))
        elif job['kind'] == 'release':
            result = release.build(conn, root, request['releaseId'], python, report, options.get('generator'))
        else:
            result = release.verify(conn, root, request['releaseId'], python, report, options.get('generator'))
        conn.execute("""UPDATE base_model_jobs SET status='completed', result=%s, progress=%s, heartbeat_at=now(),
            finished_at=now() WHERE id=%s""", (Jsonb(result), Jsonb({'stage': 'done'}), job['id']))
    except importer.Cancelled:
        if job['kind'] == 'import':  # Cancel discards the partial download; a failure keeps it for Retry.
            shutil.rmtree(importer.staging_folder(root, request['repoId'], request['revision']), ignore_errors=True)
        conn.execute("UPDATE base_model_jobs SET status='cancelled', finished_at=now() WHERE id=%s", (job['id'],))
    except Exception as exc:
        if isinstance(exc, Interrupted):
            detail = 'The server stopped while this job was running. Retry to continue.'
        elif isinstance(exc, DatasetError):
            detail = str(exc)
        else:
            logger.exception('Base-model job failed')
            detail = 'The job failed while reading or writing files. Check disk space and retry.'
        try:
            conn.execute("UPDATE base_model_jobs SET status='failed', error=%s, finished_at=now() WHERE id=%s",
                         (detail, job['id']))
        except psycopg.Error:
            logger.warning('Base-model job lost its database connection; its lease will be recovered.')


def claim_bakeoff(conn, worker_id):
    """Claims every GPU job kind started from the Fine-tuning page (bake-offs, asks, releases)."""
    return claim(conn, GPU_KINDS, worker_id)


def recover_bakeoff(conn, root=None):
    recover(conn, GPU_KINDS)


class ImportWorker:
    """Downloads run here, apart from the GPU queue. One import at a time across API processes."""

    def __init__(self, url: str, root: Path):
        self.url, self.root = url, root
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self.run, name='base-model-import-worker', daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stopping.set()
        self.thread.join(timeout=10)

    def run(self):
        worker_id = uuid4()
        while not self.stopping.is_set():
            try:
                with psycopg.connect(self.url, autocommit=True, row_factory=dict_row, connect_timeout=5) as conn:
                    if not conn.execute('SELECT pg_try_advisory_lock(%s) AS locked', (IMPORT_LOCK,)).fetchone()['locked']:
                        self.stopping.wait(1)
                        continue
                    while not self.stopping.is_set():
                        recover(conn, 'import')
                        job = claim(conn, 'import', worker_id)
                        if job:
                            execute(conn, self.root, job, self.stopping)
                        else:
                            self.stopping.wait(1)
            except Exception:
                logger.warning('Base-model import worker temporarily unavailable; queued imports remain in PostgreSQL.')
                self.stopping.wait(2)
