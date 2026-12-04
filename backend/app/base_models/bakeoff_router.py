"""Read bake-off runs and record human review (Step 15 Phase C).

Runs are written by scripts/bakeoff.py under <data>/assessments/bakeoff/<run>/.
Reviews are stored next to them in reviews.json. Run folders contain manual text,
so they stay in the local data directory.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import threading
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import Field, StrictInt, StrictStr

from ..schemas import Model

router = APIRouter(prefix='/api/bakeoffs', tags=['bakeoffs'])
RUN = re.compile(r'^\d{8}T\d{6}Z$')
_lock = threading.Lock()


class Review(Model):
    repoId: Annotated[StrictStr, Field(min_length=1, max_length=200)]
    itemId: Annotated[StrictStr, Field(min_length=1, max_length=64)]
    correct: Literal['yes', 'partial', 'no'] | None = None
    clauseSupported: Literal['yes', 'no', 'not-applicable'] | None = None
    banglaQuality: Annotated[StrictInt, Field(ge=1, le=5)] | None = None
    notes: Annotated[StrictStr, Field(max_length=2000)] | None = None


def base(request: Request) -> Path:
    return request.app.state.data_root / 'assessments' / 'bakeoff'


def run_folder(request: Request, run_id: str) -> Path:
    folder = base(request) / run_id
    if not RUN.fullmatch(run_id) or not (folder / 'report.json').is_file():
        raise HTTPException(404, 'Bake-off run not found.')
    return folder


def read(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        if default is not None:
            return default
        raise HTTPException(409, f'Run file {path.name} is missing. Rerun the bake-off.') from None
    except ValueError:
        raise HTTPException(409, f'Run file {path.name} is unreadable. Rerun the bake-off.') from None


def summarize(reviews: dict) -> dict:
    """Human-review totals per model."""
    summary = {}
    for repo, entries in reviews.items():
        judged = [e for e in entries.values() if e.get('correct')]
        quality = [e['banglaQuality'] for e in entries.values() if e.get('banglaQuality')]
        summary[repo] = {
            'reviewed': len(judged),
            'correct': sum(e['correct'] == 'yes' for e in judged),
            'partial': sum(e['correct'] == 'partial' for e in judged),
            'wrong': sum(e['correct'] == 'no' for e in judged),
            'correctRate': round(sum(e['correct'] == 'yes' for e in judged) / len(judged), 3) if judged else None,
            'unsupportedCitations': sum(e.get('clauseSupported') == 'no' for e in entries.values()),
            'meanBanglaQuality': round(sum(quality) / len(quality), 2) if quality else None,
        }
    return summary


def excerpt_of(item: dict) -> str:
    content = next(m['content'] for m in item['messages'] if m['role'] == 'user')
    source = content.split('\n\nQUESTION: ')[0]
    return source.split('\n', 1)[1] if '\n' in source else source


@router.get('')
def list_runs(request: Request):
    folder = base(request)
    runs = []
    for path in sorted(folder.iterdir(), reverse=True) if folder.is_dir() else []:
        if not RUN.fullmatch(path.name) or not (path / 'report.json').is_file():
            continue
        report = read(path / 'report.json')
        reviews = summarize(read(path / 'reviews.json', {}))
        runs.append({'id': path.name, 'promptSet': report['promptSet'], 'maxNewTokens': report['maxNewTokens'],
                     'models': [{'repoId': m['repoId'], 'revision': m['revision'], 'error': m.get('error'),
                                 'metrics': m.get('metrics'), 'review': reviews.get(m['repoId'])} for m in report['models']]})
    return runs


@router.get('/{run_id}')
def get_run(run_id: str, request: Request):
    folder = run_folder(request, run_id)
    report = read(folder / 'report.json')
    prompt_set = read(folder / 'prompt-set.json')
    outputs = {}
    for model in report['models']:
        if model.get('error'):
            continue
        name = model['repoId'].split('/')[-1]
        results = {r['id']: r for r in map(json.loads, (folder / name / 'outputs.jsonl').read_text(encoding='utf-8').splitlines())}
        scores = {s['id']: s for s in read(folder / name / 'scores.json')}
        outputs[model['repoId']] = {item: {**results[item], 'scores': scores.get(item)} for item in results}
    reviews = read(folder / 'reviews.json', {})
    items = [{'id': i['id'], 'kind': i['kind'], 'clause': i['clause'], 'sourceLabel': i['sourceLabel'], 'family': i['family'],
              'question': i['question'], 'expected': i['expected'], 'excerpt': excerpt_of(i)} for i in prompt_set['items']]
    return {'id': run_id, 'promptSet': {**report['promptSet'], 'provenance': prompt_set.get('provenance'),
                                        'insufficientReply': prompt_set.get('insufficientReply')},
            'maxNewTokens': report['maxNewTokens'], 'models': report['models'], 'items': items, 'outputs': outputs,
            'reviews': reviews, 'reviewSummary': summarize(reviews)}


@router.put('/{run_id}/reviews')
def save_review(run_id: str, body: Review, request: Request):
    folder = run_folder(request, run_id)
    report = read(folder / 'report.json')
    if body.repoId not in {m['repoId'] for m in report['models'] if not m.get('error')}:
        raise HTTPException(404, 'That model is not part of this run.')
    if body.itemId not in {i['id'] for i in read(folder / 'prompt-set.json')['items']}:
        raise HTTPException(404, 'That item is not part of this run.')
    with _lock:  # Read-modify-write of one small file; replace atomically.
        reviews = read(folder / 'reviews.json', {})
        entry = {k: v for k, v in body.model_dump().items() if k not in ('repoId', 'itemId')}
        entry['updatedAt'] = datetime.now(timezone.utc).isoformat()
        reviews.setdefault(body.repoId, {})[body.itemId] = entry
        temporary = folder / 'reviews.json.tmp'
        temporary.write_text(json.dumps(reviews, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
        os.replace(temporary, folder / 'reviews.json')
    return {'review': entry, 'summary': summarize(reviews)[body.repoId]}
