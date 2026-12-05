"""Q&A dataset API for fine-tuning (Step 15 Phase D). Workspace-level, like base models."""
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import Field, StrictInt, StrictStr

from ..base_models import store as base_store
from ..datasets.storage import DatasetError, checksum, storage_path
from ..schemas import Model
from ..training.runtime import BACKEND, child_environment, finetune_python
from . import sources, store
from .template import INSUFFICIENT_REPLY, SYSTEM, TEMPLATE_VERSION, messages

router = APIRouter(prefix='/api/sft', tags=['sft'])
Name = Annotated[StrictStr, Field(min_length=1, max_length=120)]


class PlanUpdate(Model):
    assignments: dict[Annotated[StrictStr, Field(max_length=200)], Literal['train', 'validation', 'test', 'excluded']]
    confirm: bool = False
    reviewer: Annotated[StrictStr, Field(max_length=120)] | None = None


class ExampleEdit(Model):
    revision: Annotated[StrictInt, Field(ge=0)]
    kind: Literal['answered', 'insufficient'] | None = None
    question: Annotated[StrictStr, Field(max_length=1000)] | None = None
    excerpt: Annotated[StrictStr, Field(max_length=12000)] | None = None
    answer: Annotated[StrictStr, Field(max_length=4000)] | None = None
    clauses: Annotated[list[Annotated[StrictStr, Field(max_length=64)]], Field(max_length=8)] | None = None
    sourceLabel: Annotated[StrictStr, Field(max_length=120)] | None = None


class ReviewDecision(Model):
    revision: Annotated[StrictInt, Field(ge=0)]
    decision: Literal['approve', 'reject', 'reopen']
    reviewer: Name
    notes: Annotated[StrictStr, Field(max_length=2000)] | None = None


class Publish(Model):
    reviewer: Name
    note: Annotated[StrictStr, Field(max_length=2000)] | None = None


class Preview(Model):
    baseModelId: UUID
    exampleId: UUID | None = None
    maxLength: Annotated[StrictInt, Field(ge=128, le=8192)] = 2048
    allApproved: bool = False


def catalog(request: Request) -> sources.Catalog:
    return sources.load(request.app.state.source_root)


def failure(exc: DatasetError, status=409):
    return HTTPException(status, str(exc))


@router.get('/template')
def template():
    return {'version': TEMPLATE_VERSION, 'system': SYSTEM, 'insufficientReply': INSUFFICIENT_REPLY,
            'userTurn': 'SOURCE (<source label>):\n<excerpt>\n\nQUESTION: <question>'}


@router.get('/split-plan')
def get_plan(request: Request):
    with request.app.state.pool.connection() as conn:
        return store.plan_view(conn, catalog(request))


@router.put('/split-plan')
def put_plan(body: PlanUpdate, request: Request):
    with request.app.state.pool.connection() as conn:
        try:
            store.save_plan(conn, catalog(request), body.assignments, body.confirm, body.reviewer)
        except DatasetError as exc:
            raise failure(exc, 422) from None
        return store.plan_view(conn, catalog(request))


@router.get('/summary')
def summary(request: Request):
    with request.app.state.pool.connection() as conn:
        return store.summary(conn, catalog(request))


@router.get('/draft-files')
def draft_files(request: Request):
    with request.app.state.pool.connection() as conn:
        return store.list_draft_files(conn, request.app.state.data_root)


@router.post('/draft-files/{name}/import')
def import_drafts(name: str, request: Request):
    with request.app.state.pool.connection() as conn:
        try:
            return store.import_drafts(conn, request.app.state.data_root, catalog(request), name)
        except LookupError:
            raise HTTPException(404, 'Draft file not found in the data/sft-drafts folder.') from None
        except DatasetError as exc:
            raise failure(exc, 422) from None


@router.get('/examples')
def list_examples(request: Request, status: Literal['draft', 'approved', 'rejected'] | None = None,
                  family: Annotated[str | None, Query(max_length=200)] = None,
                  kind: Literal['answered', 'insufficient'] | None = None):
    clauses, values = [], []
    for column, value in (('status', status), ('family', family), ('kind', kind)):
        if value:
            clauses.append(f'{column}=%s')
            values.append(value)
    with request.app.state.pool.connection() as conn:
        plan = store.get_plan(conn)
        rows = conn.execute('SELECT * FROM sft_examples' + (' WHERE ' + ' AND '.join(clauses) if clauses else '')
                            + ' ORDER BY family, created_at, id LIMIT 2000', values).fetchall()
        found = catalog(request)
        return [store.public(r, found, plan) for r in rows]


@router.patch('/examples/{example_id}')
def edit_example(example_id: UUID, body: ExampleEdit, request: Request):
    changes = body.model_dump(exclude_none=True, exclude={'revision'})
    with request.app.state.pool.connection() as conn:
        try:
            row = store.edit(conn, catalog(request), example_id, body.revision, changes)
        except LookupError:
            raise HTTPException(404, 'Example not found.') from None
        except DatasetError as exc:
            raise failure(exc, 409 if 'another tab' in str(exc) else 422) from None
        return store.public(row, catalog(request), store.get_plan(conn))


@router.post('/examples/{example_id}/review')
def review_example(example_id: UUID, body: ReviewDecision, request: Request):
    with request.app.state.pool.connection() as conn:
        try:
            row = store.review(conn, catalog(request), example_id, body.revision, body.decision, body.reviewer, body.notes)
        except LookupError:
            raise HTTPException(404, 'Example not found.') from None
        except DatasetError as exc:
            raise failure(exc, 409 if 'another tab' in str(exc) else 422) from None
        return store.public(row, catalog(request), store.get_plan(conn))


@router.get('/versions')
def list_versions(request: Request):
    with request.app.state.pool.connection() as conn:
        rows = conn.execute('SELECT * FROM sft_versions ORDER BY version DESC').fetchall()
    return [{'id': str(r['id']), 'version': r['version'], 'manifest': r['manifest'], 'createdAt': r['created_at'].isoformat()}
            for r in rows]


@router.post('/versions', status_code=201)
def publish(body: Publish, request: Request):
    with request.app.state.pool.connection() as conn:
        try:
            row = store.publish(conn, request.app.state.data_root, catalog(request), body.reviewer, body.note)
        except DatasetError as exc:
            raise failure(exc) from None
    return {'id': str(row['id']), 'version': row['version'], 'manifest': row['manifest'], 'createdAt': row['created_at'].isoformat()}


def tokenizer_directory(conn, root: Path, model_id: UUID) -> Path:
    """Check the tokenizer and config files of an imported base; weights are not needed for a preview."""
    row = base_store.find(conn, model_id)
    directory = storage_path(root, row['storage_key'])
    for name, entry in row['manifest']['files'].items():
        if name.endswith('.safetensors'):
            continue
        path = directory / name
        if not path.is_file() or checksum(path) != entry['sha256']:
            raise DatasetError('Base model files changed after import. Delete and re-import it.')
    return directory


@router.post('/preview')
def preview(body: Preview, request: Request):
    """Render examples with the base model's chat template and show which tokens are trained."""
    with request.app.state.pool.connection() as conn:
        try:
            directory = tokenizer_directory(conn, request.app.state.data_root, body.baseModelId)
        except DatasetError as exc:
            raise HTTPException(404 if 'not found' in str(exc) else 409, str(exc)) from None
        target = None
        if body.exampleId:
            try:
                target = store.find(conn, body.exampleId)
            except LookupError:
                raise HTTPException(404, 'Example not found.') from None
        approved = conn.execute("SELECT * FROM sft_examples WHERE status='approved' ORDER BY created_at, id").fetchall() \
            if body.allApproved else []
    turns = lambda row: messages(row['source_label'], row['excerpt'], row['question'], row['answer'])  # noqa: E731
    payload = {'modelDirectory': str(directory), 'maxLength': body.maxLength, 'preview': turns(target) if target else None,
               'conversations': [turns(r) for r in approved]}
    with tempfile.TemporaryDirectory(prefix='sft-preview-') as folder:
        path = Path(folder) / 'request.json'
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
        python = finetune_python()
        if not python.is_file():
            raise HTTPException(409, 'The fine-tuning runtime is not installed.')
        try:
            process = subprocess.run([str(python), '-m', 'app.sft.preview_process', str(path)], cwd=BACKEND,
                                     env=child_environment(), capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            raise HTTPException(504, 'The token preview took too long.') from None
    try:
        result = json.loads(process.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        raise HTTPException(500, 'The token preview produced no result.') from None
    if process.returncode or 'error' in result:
        raise HTTPException(409, f"Token preview failed: {result.get('error', 'unknown error')}")
    if 'lengths' in result:
        ids = [str(r['id']) for r in approved]
        for entry in result['lengths']['rejected']:
            entry['exampleId'] = ids[entry.pop('index')]
    return {'templateVersion': TEMPLATE_VERSION, 'maxLength': body.maxLength, **result}
