"""Workspace-level base-model API. Imports run from scripts/import_base_model.py."""
from datetime import datetime, timezone
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from psycopg.types.json import Jsonb
from pydantic import Field, StrictStr

from ..datasets.storage import DatasetError
from ..schemas import Model
from . import store

router = APIRouter(prefix='/api/base-models', tags=['base-models'])


class LicenseConfirmation(Model):
    acknowledged: Literal[True]
    usage: Literal['personal-study', 'research', 'organization']
    note: Annotated[StrictStr, Field(max_length=1000)] | None = None


def lookup(conn, model_id):
    try:
        return store.find(conn, model_id)
    except DatasetError as exc:
        raise HTTPException(404, str(exc)) from None


@router.get('')
def list_models(request: Request):
    with request.app.state.pool.connection() as conn:
        return [store.public(r) for r in conn.execute('SELECT * FROM base_models ORDER BY created_at DESC, id').fetchall()]


@router.get('/{model_id}')
def get_model(model_id: UUID, request: Request):
    with request.app.state.pool.connection() as conn:
        return store.public(lookup(conn, model_id))


@router.post('/{model_id}/license')
def confirm_license(model_id: UUID, body: LicenseConfirmation, request: Request):
    with request.app.state.pool.connection() as conn:
        row = lookup(conn, model_id)
        if row['license_status'] == 'confirmed':
            raise HTTPException(409, 'The license is already confirmed for this model.')
        confirmation = {'usage': body.usage, 'note': body.note, 'license': row['manifest']['license'].get('id'),
                        'confirmedAt': datetime.now(timezone.utc).isoformat()}
        row = conn.execute("UPDATE base_models SET license_status='confirmed', license_confirmation=%s WHERE id=%s RETURNING *",
                           (Jsonb(confirmation), model_id)).fetchone()
        return store.public(row)


@router.post('/{model_id}/verify')
def verify_model(model_id: UUID, request: Request):
    """Re-hash every file. Does not load the model."""
    with request.app.state.pool.connection() as conn:
        row = lookup(conn, model_id)
        try:
            store.verify_files(request.app.state.data_root, row)
        except DatasetError as exc:
            raise HTTPException(409, str(exc)) from None
        return {'id': str(model_id), 'filesVerified': len(row['manifest']['files'])}


@router.delete('/{model_id}', status_code=204)
def delete_model(model_id: UUID, request: Request):
    with request.app.state.pool.connection() as conn:
        lookup(conn, model_id)
        try:
            store.delete(conn, request.app.state.data_root, model_id)
        except DatasetError as exc:
            raise HTTPException(409, str(exc)) from None
