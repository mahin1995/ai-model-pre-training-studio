"""Phase F API (Step 15): ask a candidate, open the final test once, build and check releases."""
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import Field, StrictBool, StrictInt, StrictStr, model_validator

from ..base_models import bakeoff, jobs
from ..datasets.storage import DatasetError, storage_path
from ..schemas import Model
from . import evaluation, release

router = APIRouter(tags=['evaluation'])
Name = Annotated[StrictStr, Field(min_length=1, max_length=120)]


class Ask(Model):
    baseModelId: UUID | None = None
    checkpointId: UUID | None = None
    sourceLabel: Annotated[StrictStr, Field(min_length=1, max_length=120)]
    excerpt: Annotated[StrictStr, Field(min_length=1, max_length=12000)]
    question: Annotated[StrictStr, Field(min_length=1, max_length=1000)]
    maxNewTokens: Annotated[StrictInt, Field(ge=16, le=1024)] = 384

    @model_validator(mode='after')
    def one_candidate(self):
        if (self.baseModelId is None) == (self.checkpointId is None):
            raise ValueError('Choose either a base model or a fine-tuned checkpoint.')
        return self


class FinalTest(Model):
    sftVersionId: UUID
    baseModelId: UUID
    checkpointIds: Annotated[list[UUID], Field(min_length=1, max_length=4)]
    maxNewTokens: Annotated[StrictInt, Field(ge=32, le=2048)] = 384
    frozenBy: Name
    note: Annotated[StrictStr, Field(max_length=2000)] | None = None
    confirm: StrictBool


class CreateRelease(Model):
    name: Name
    checkpointId: UUID
    evaluationRuns: Annotated[list[Annotated[StrictStr, Field(pattern=bakeoff.RUN.pattern)]], Field(max_length=8)] = []
    limitations: Annotated[StrictStr, Field(min_length=1, max_length=8000)]
    createdBy: Name


def failure(exc: DatasetError):
    return HTTPException(404 if 'not found' in str(exc) else 409, str(exc))


@router.post('/api/finetune/ask', status_code=201)
def ask(body: Ask, request: Request):
    payload = body.model_dump(mode='json')
    with request.app.state.pool.connection() as conn:
        try:
            evaluation.check_ask(conn, request.app.state.data_root, payload)
            return jobs.public(jobs.enqueue(conn, 'ask', payload))
        except DatasetError as exc:
            raise failure(exc) from None


@router.get('/api/finetune/final-tests')
def list_final_tests(request: Request):
    with request.app.state.pool.connection() as conn:
        rows = conn.execute('SELECT * FROM final_tests ORDER BY created_at DESC').fetchall()
    return {'thresholds': evaluation.THRESHOLDS, 'finalTests': [evaluation.public_final_test(r) for r in rows]}


@router.post('/api/finetune/final-tests', status_code=201)
def open_final_test(body: FinalTest, request: Request):
    if not body.confirm:
        raise HTTPException(422, 'Confirm that the candidates and thresholds are final before opening the test.')
    with request.app.state.pool.connection() as conn:
        try:
            row, job = evaluation.create_final_test(conn, request.app.state.data_root, body.sftVersionId, body.baseModelId,
                                                    body.checkpointIds, body.frozenBy, body.maxNewTokens, body.note)
        except DatasetError as exc:
            raise failure(exc) from None
    return {'finalTest': evaluation.public_final_test(row), 'job': jobs.public(job)}


@router.get('/api/evaluation-runs/{run_id}/comparison')
def comparison(run_id: str, candidate: str, request: Request):
    try:
        report, reviews = release.run_report(request.app.state.data_root, run_id)
    except DatasetError as exc:
        raise HTTPException(404, str(exc)) from None
    result = evaluation.compare(report, reviews, candidate)
    if result is None:
        raise HTTPException(404, 'That candidate is not part of this run.')
    return {**result, 'runId': run_id, 'finalTest': report.get('finalTest')}


@router.get('/api/releases')
def list_releases(request: Request):
    with request.app.state.pool.connection() as conn:
        return [release.public(r) for r in conn.execute('SELECT * FROM releases ORDER BY created_at DESC').fetchall()]


@router.post('/api/releases', status_code=201)
def create_release(body: CreateRelease, request: Request):
    with request.app.state.pool.connection() as conn:
        try:
            row, job = release.create(conn, request.app.state.data_root, body.name, body.checkpointId, body.evaluationRuns,
                                      body.limitations, body.createdBy)
        except DatasetError as exc:
            raise failure(exc) from None
    return {'release': release.public(row), 'job': jobs.public(job)}


def lookup(conn, release_id):
    try:
        return release.find(conn, release_id)
    except LookupError:
        raise HTTPException(404, 'Release not found.') from None


@router.post('/api/releases/{release_id}/verify', status_code=201)
def verify_release(release_id: UUID, request: Request):
    with request.app.state.pool.connection() as conn:
        row = lookup(conn, release_id)
        if row['status'] != 'ready':
            raise HTTPException(409, 'Only a ready release can be checked.')
        return jobs.public(jobs.enqueue(conn, 'release-verify', {'releaseId': str(release_id)}))


@router.get('/api/releases/{release_id}/report')
def release_report(release_id: UUID, request: Request):
    with request.app.state.pool.connection() as conn:
        row = lookup(conn, release_id)
    folder = storage_path(request.app.state.data_root, row['storage_key'])
    path = folder / 'package' / 'evaluation' / 'REPORT.md'
    if row['status'] != 'ready' or not path.is_file():
        raise HTTPException(409, 'The release is not built yet.')
    return {'markdown': path.read_text(encoding='utf-8')}


@router.get('/api/releases/{release_id}/download')
def download_release(release_id: UUID, request: Request):
    with request.app.state.pool.connection() as conn:
        row = lookup(conn, release_id)
    path = storage_path(request.app.state.data_root, row['storage_key']) / 'release.zip'
    if row['status'] != 'ready' or not path.is_file():
        raise HTTPException(409, 'The release is not built yet.')
    safe = ''.join(c if c.isalnum() or c in '-_' else '-' for c in row['name'])[:60] or 'release'
    return FileResponse(path, media_type='application/zip', filename=f'{safe}.zip')


@router.delete('/api/releases/{release_id}', status_code=204)
def delete_release(release_id: UUID, request: Request):
    with request.app.state.pool.connection() as conn:
        lookup(conn, release_id)
        try:
            release.delete(conn, request.app.state.data_root, release_id)
        except DatasetError as exc:
            raise HTTPException(409, str(exc)) from None
