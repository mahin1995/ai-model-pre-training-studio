"""LoRA fine-tuning API (Step 15 Phase E). Runs execute in the GPU worker queue."""
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from pydantic import Field, StrictBool, StrictInt, StrictStr

from ..datasets.storage import DatasetError
from ..schemas import Model
from . import finetune

router = APIRouter(prefix='/api/finetune', tags=['finetune'])
Number = lambda low, high: Annotated[float, Field(ge=low, le=high, allow_inf_nan=False)]  # noqa: E731
Integer = lambda low, high: Annotated[StrictInt, Field(ge=low, le=high)]  # noqa: E731


class Config(Model):
    loraRank: Literal[4, 8, 16, 32, 64] = 16
    loraAlpha: Integer(1, 256) = 32
    loraDropout: Number(0, 0.3) = 0.05
    learningRate: Number(1e-5, 5e-4) = 2e-4
    warmupRatio: Number(0, 0.1) = 0.04
    weightDecay: Number(0, 0.1) = 0.0
    microBatch: Integer(1, 8) = 2
    effectiveBatch: Integer(1, 64) = 16
    maxSequence: Integer(256, 4096) = 1536
    epochs: Integer(1, 5) = 3
    evalEvery: Integer(1, 1000) = 4
    samplePrompts: Integer(0, 5) = 2
    sampleMaxTokens: Integer(16, 512) = 192
    gradientCheckpointing: StrictBool = True
    seed: Integer(0, 2**31 - 1) = 1234
    device: Literal['auto', 'cuda', 'cpu'] = 'auto'


class Start(Model):
    runId: UUID
    step: Integer(1, 10**7)


class CreateRun(Model):
    name: Annotated[StrictStr, Field(min_length=1, max_length=120)]
    baseModelId: UUID
    sftVersionId: UUID
    config: Config = Config()
    initFrom: Start | None = None


def fail(exc: DatasetError, status=409):
    return HTTPException(status, str(exc))


@router.get('/defaults')
def defaults():
    return {'config': finetune.DEFAULTS, 'maxBaseBytes': finetune.MAX_BASE_BYTES, 'keepLatest': finetune.KEEP_LATEST}


@router.get('/runs')
def list_runs(request: Request):
    with request.app.state.pool.connection() as conn:
        rows = conn.execute('SELECT * FROM finetune_runs ORDER BY created_at DESC LIMIT 100').fetchall()
        return [finetune.public(conn, row) for row in rows]


@router.post('/runs', status_code=201)
def create_run(body: CreateRun, request: Request):
    with request.app.state.pool.connection() as conn:
        try:
            row = finetune.create(conn, request.app.state.data_root, body.name, body.baseModelId, body.sftVersionId,
                                  body.config.model_dump(), body.initFrom.model_dump(mode='json') if body.initFrom else None)
        except DatasetError as exc:
            raise fail(exc, 409 if 'already' in str(exc) else 422) from None
        return finetune.public(conn, row)


def lookup(conn, run_id):
    try:
        return finetune.find(conn, run_id)
    except LookupError:
        raise HTTPException(404, 'Fine-tuning run not found.') from None


@router.get('/runs/{run_id}')
def get_run(run_id: UUID, request: Request):
    with request.app.state.pool.connection() as conn:
        return finetune.public(conn, lookup(conn, run_id))


@router.get('/runs/{run_id}/metrics')
def get_metrics(run_id: UUID, request: Request):
    with request.app.state.pool.connection() as conn:
        row = lookup(conn, run_id)
    return finetune.metrics(request.app.state.data_root, row)


def action(request: Request, run_id: UUID, operation):
    with request.app.state.pool.connection() as conn:
        lookup(conn, run_id)
        try:
            row = operation(conn, run_id)
        except DatasetError as exc:
            raise fail(exc) from None
        return finetune.public(conn, row)


@router.post('/runs/{run_id}/cancel')
def cancel_run(run_id: UUID, request: Request):
    return action(request, run_id, finetune.cancel)


@router.post('/runs/{run_id}/resume')
def resume_run(run_id: UUID, request: Request):
    return action(request, run_id, finetune.resume)


@router.delete('/runs/{run_id}', status_code=204)
def delete_run(run_id: UUID, request: Request):
    with request.app.state.pool.connection() as conn:
        lookup(conn, run_id)
        try:
            finetune.delete(conn, request.app.state.data_root, run_id)
        except DatasetError as exc:
            raise fail(exc) from None
