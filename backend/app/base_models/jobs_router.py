"""Start, watch, cancel and retry base-model imports and bake-offs from the UI (Step 15)."""
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import Field, StrictInt, StrictStr

from ..datasets.storage import DatasetError
from ..schemas import Model
from . import bakeoff, importer, jobs, store

router = APIRouter(tags=['base-model-jobs'])


class ImportRequest(Model):
    repoId: Annotated[StrictStr, Field(pattern=store.REPO.pattern)]
    revision: Annotated[StrictStr, Field(pattern=store.REVISION.pattern)]


class BakeoffRequest(Model):
    promptSet: Annotated[StrictStr, Field(pattern=bakeoff.PROMPT_FILE.pattern)]
    modelIds: Annotated[list[UUID], Field(min_length=1, max_length=8)]
    maxNewTokens: Annotated[StrictInt, Field(ge=32, le=2048)] = 384
    runId: Annotated[StrictStr, Field(pattern=bakeoff.RUN.pattern)] | None = None


def conflict(exc: DatasetError):
    return HTTPException(409, str(exc))


@router.get('/api/base-model-lookup')
def lookup(repoId: Annotated[str, Query(max_length=200)]):
    """Current commit, license and size of a Hugging Face model. Downloads no weights."""
    try:
        return importer.lookup(repoId.strip())
    except DatasetError as exc:
        raise HTTPException(422 if 'repository ID' in str(exc) else 502, str(exc)) from None


@router.get('/api/prompt-sets')
def prompt_sets(request: Request):
    return bakeoff.list_prompt_sets(request.app.state.data_root)


@router.get('/api/base-model-jobs')
def list_jobs(request: Request):
    with request.app.state.pool.connection() as conn:
        rows = conn.execute("""SELECT * FROM base_model_jobs
            WHERE status IN ('queued','running') OR created_at > now() - interval '7 days'
            ORDER BY created_at DESC, id LIMIT 50""").fetchall()
    return [jobs.public(r) for r in rows]


@router.post('/api/base-model-jobs/imports', status_code=201)
def start_import(body: ImportRequest, request: Request):
    with request.app.state.pool.connection() as conn:
        try:
            jobs.check_import(conn, body.repoId, body.revision)
            return jobs.public(jobs.enqueue(conn, 'import', body.model_dump()))
        except DatasetError as exc:
            raise conflict(exc) from None


@router.post('/api/base-model-jobs/bakeoffs', status_code=201)
def start_bakeoff(body: BakeoffRequest, request: Request):
    payload = body.model_dump(mode='json')
    if len(set(payload['modelIds'])) != len(payload['modelIds']):
        raise HTTPException(422, 'Each model can be chosen once.')
    with request.app.state.pool.connection() as conn:
        try:
            jobs.check_bakeoff(conn, request.app.state.data_root, payload)
            return jobs.public(jobs.enqueue(conn, 'bakeoff', payload))
        except DatasetError as exc:
            raise (HTTPException(404, str(exc)) if 'not found' in str(exc) else conflict(exc)) from None


@router.post('/api/base-model-jobs/{job_id}/cancel')
def cancel(job_id: UUID, request: Request):
    with request.app.state.pool.connection() as conn:
        try:
            return jobs.public(jobs.cancel(conn, job_id))
        except LookupError:
            raise HTTPException(404, 'Job not found.') from None
        except DatasetError as exc:
            raise conflict(exc) from None


@router.post('/api/base-model-jobs/{job_id}/retry', status_code=201)
def retry(job_id: UUID, request: Request):
    with request.app.state.pool.connection() as conn:
        try:
            return jobs.public(jobs.retry(conn, request.app.state.data_root, job_id))
        except LookupError:
            raise HTTPException(404, 'Job not found.') from None
        except DatasetError as exc:
            raise conflict(exc) from None
