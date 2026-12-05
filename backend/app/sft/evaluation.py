"""Phase F evaluation: ask a candidate one question, and open the final test once (Step 15).

Candidates are base models (zero-shot) and fine-tuned checkpoints (base + LoRA).
Both use the bake-off generator, so prompts, chat template and greedy decoding are
identical. The final test is a bake-off run over the published test split of a
dataset version; its candidates, thresholds and decoding are frozen first, and a
dataset version's test split can be opened only once.
"""
import hashlib
import json
from pathlib import Path
import shutil
from uuid import uuid4

from psycopg.errors import UniqueViolation
from psycopg.types.json import Jsonb

from ..base_models import bakeoff, store as base_store
from ..datasets.storage import DatasetError
from . import store as sft_store
from .template import INSUFFICIENT_REPLY, messages

# Fixed before any final-test result is seen (plan, Phase C). Stored with each final test.
THRESHOLDS = {'allFactsRate': ['>=', 0.85], 'citationRate': ['>=', 0.90], 'abstainRate': ['>=', 0.90],
              'falseAbstainRate': ['<=', 0.05], 'banglaMajorityRate': ['>=', 0.95], 'reviewedCorrectRate': ['>=', 0.90],
              'unsupportedCitations': ['<=', 0]}


# --- Ask -------------------------------------------------------------------------------------------------

def check_ask(conn, root: Path, request: dict):
    candidate(conn, root, request)


def candidate(conn, root: Path, request: dict, verify=False) -> dict:
    if request.get('checkpointId'):
        return bakeoff.resolve_candidates(conn, root, [], [request['checkpointId']], verify=verify)[0]
    return bakeoff.resolve_candidates(conn, root, [request['baseModelId']], [], verify=verify)[0]


def ask(conn, root: Path, job_id, request: dict, python: Path, report, generator=None) -> dict:
    generator = generator or bakeoff.generate
    chosen = candidate(conn, root, request, verify=True)
    report('verifying', model=chosen['key'])
    directory, _ = base_store.verified_model(conn, root, chosen['base']['id'])
    folder = root / 'assessments' / 'ask' / str(job_id)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    try:
        turns = messages(request['sourceLabel'], request['excerpt'], request['question'])
        generate_request = {'runDirectory': str(folder), 'modelDirectory': str(directory),
                            'maxNewTokens': request['maxNewTokens'], 'items': [{'id': 'ask', 'messages': turns}]}
        if chosen['adapter']:
            generate_request['adapterDirectory'] = chosen['adapter']['folder']
        (folder / 'request.json').write_text(json.dumps(generate_request, ensure_ascii=False), encoding='utf-8')
        code, output = generator(python, folder / 'request.json', lambda stage, **p: report(stage, model=chosen['key'], **p),
                                 1, folder / 'outputs.jsonl')
        if code:
            raise DatasetError('Generation failed: ' + (output.strip().splitlines() or ['no output'])[-1][:400])
        answer = json.loads((folder / 'outputs.jsonl').read_text(encoding='utf-8').splitlines()[0])
        summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    return {'model': chosen['key'], 'output': answer['output'], 'outputTokens': answer['outputTokens'],
            'hitLimit': answer['hitLimit'], 'endedWithEos': answer.get('endedWithEos'), 'seconds': answer['seconds'],
            'device': summary.get('deviceName')}


# --- Final test --------------------------------------------------------------------------------------------

def final_folder(root: Path) -> Path:
    return root / 'assessments' / 'final-test'


def test_items(root: Path, version) -> list[dict]:
    directory = sft_store.verify_version(root, version)
    entry = version['manifest']['splits'].get('test') or {}
    path = directory / entry.get('filename', 'test.jsonl')
    records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()] if path.is_file() else []
    return [{'id': r['id'], 'kind': r['kind'], 'clause': ', '.join(r['clauses']) or '—', 'clauses': r['clauses'],
             'sourceLabel': r['sourceLabel'], 'family': r['family'], 'question': r['question'], 'expected': r['answer'],
             'reference': r['answer'], 'facts': None, 'messages': r['messages'][:-1]} for r in records]


def prompt_set(root: Path, version) -> Path:
    """Write the final-test prompt set for a dataset version. The content is deterministic, so its hash is stable."""
    items = test_items(root, version)
    if not items:
        raise DatasetError(f"Dataset version {version['version']} has no final-test examples.")
    folder = final_folder(root)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"final-test-v{version['version']}.json"
    data = {'name': 'final-test', 'version': version['version'], 'insufficientReply': INSUFFICIENT_REPLY,
            'provenance': {'reviewStatus': 'reviewed (published dataset version)', 'draftedBy': 'see dataset provenance',
                           'datasetVersionId': str(version['id'])}, 'items': items}
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True) + '\n', encoding='utf-8')
    return path


def public_final_test(row) -> dict:
    return {'id': str(row['id']), 'sftVersionId': str(row['sft_version_id']), 'protocol': row['protocol'],
            'runId': row['run_id'], 'frozenBy': row['frozen_by'], 'createdAt': row['created_at'].isoformat()}


def create_final_test(conn, root: Path, sft_version_id, base_model_id, checkpoint_ids: list, frozen_by: str,
                      max_new_tokens: int, note: str | None) -> tuple[dict, dict]:
    """Freeze the protocol and queue the one final-test run. Returns (final test row, job row)."""
    from ..base_models import jobs  # Imported here to avoid an import cycle.
    if not frozen_by.strip():
        raise DatasetError('Enter your name to freeze the protocol.')
    version = conn.execute('SELECT * FROM sft_versions WHERE id=%s', (sft_version_id,)).fetchone()
    if not version:
        raise DatasetError('Dataset version not found.')
    if conn.execute('SELECT 1 FROM final_tests WHERE sft_version_id=%s', (sft_version_id,)).fetchone():
        raise DatasetError(f"The final test of dataset version {version['version']} was already opened. It can be opened only once.")
    if not checkpoint_ids:
        raise DatasetError('Choose the fine-tuned checkpoint(s) to test against the zero-shot base.')
    candidates = bakeoff.resolve_candidates(conn, root, [base_model_id], checkpoint_ids)
    base = candidates[0]['base']
    for c in candidates[1:]:
        if c['base']['id'] != base['id']:
            raise DatasetError('Every fine-tuned checkpoint must be trained on the chosen zero-shot base.')
    path = prompt_set(root, version)
    run_id = bakeoff.new_run_id(root)
    protocol = {'candidates': [{'key': c['key'], **({'adapter': c['adapter']} if c['adapter'] else {'baseModelId': str(base['id'])})}
                               for c in candidates],
                'baseModelId': str(base['id']), 'checkpointIds': [str(c) for c in checkpoint_ids],
                'thresholds': THRESHOLDS, 'maxNewTokens': max_new_tokens, 'decoding': 'greedy, thinking disabled',
                'promptSet': {'file': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                              'items': len(json.loads(path.read_text(encoding='utf-8'))['items'])},
                'datasetVersion': version['version'], 'note': (note or '').strip() or None}
    try:
        with conn.transaction():
            row = conn.execute('''INSERT INTO final_tests (id, sft_version_id, protocol, run_id, frozen_by)
                VALUES (%s,%s,%s,%s,%s) RETURNING *''', (uuid4(), version['id'], Jsonb(protocol), run_id, frozen_by.strip())).fetchone()
            job = jobs.enqueue(conn, 'bakeoff', {'finalTestId': str(row['id']), 'promptSet': path.name,
                                                 'modelIds': [str(base['id'])], 'adapterIds': protocol['checkpointIds'],
                                                 'maxNewTokens': max_new_tokens, 'runId': run_id})
    except UniqueViolation:
        raise DatasetError('The final test of this dataset version was already opened.') from None
    (bakeoff.runs_folder(root) / run_id).mkdir(parents=True, exist_ok=True)  # Reserve the run id.
    return row, job


def run_final_test(conn, root: Path, request: dict, python: Path, report, generator=None) -> dict:
    row = conn.execute('SELECT * FROM final_tests WHERE id=%s', (request['finalTestId'],)).fetchone()
    if not row:
        raise DatasetError('Final test not found.')
    protocol = row['protocol']
    version = conn.execute('SELECT * FROM sft_versions WHERE id=%s', (row['sft_version_id'],)).fetchone()
    path = prompt_set(root, version)
    if hashlib.sha256(path.read_bytes()).hexdigest() != protocol['promptSet']['sha256']:
        raise DatasetError('The final-test examples changed after the protocol was frozen.')
    return bakeoff.run_bakeoff(conn, root, None, [protocol['baseModelId']], protocol['maxNewTokens'], python, report,
                               run_id=row['run_id'], adapter_ids=protocol['checkpointIds'], prompt_path=path, create_run=True,
                               generator=generator or bakeoff.generate,
                               extra={'finalTest': {'id': str(row['id']), 'datasetVersion': version['version'],
                                                    'frozenBy': row['frozen_by'], 'thresholds': protocol['thresholds']}})


# --- Comparison --------------------------------------------------------------------------------------------

MEASURES = [('allFactsRate', 'All key facts present', 1), ('factRecall', 'Fact recall', 1),
            ('citationRate', 'Clause cited', 1), ('abstainRate', 'Correct abstention', 1),
            ('exactAbstainRate', 'Exact abstention reply', 1), ('falseAbstainRate', 'False abstention', -1),
            ('banglaMajorityRate', 'Bangla-majority answers', 1), ('repetitionRate', 'Repetitive answers', -1),
            ('hitLimitRate', 'Cut off at the token limit', -1)]


def compare(report: dict, reviews: dict, key: str) -> dict | None:
    """Candidate versus its zero-shot base in one run: each measure, the change, and whether it improved."""
    models = {m['repoId']: m for m in report['models'] if not m.get('error')}
    candidate = models.get(key)
    if not candidate:
        return None
    baseline = models.get(candidate.get('baseRepoId', ''))
    from ..base_models.bakeoff_router import summarize
    reviewed = summarize(reviews)
    rows = []

    def add(name, label, value, base_value, direction):
        change = None if value is None or base_value is None else round(value - base_value, 4)
        rows.append({'measure': name, 'label': label, 'candidate': value, 'baseline': base_value, 'change': change,
                     'better': None if change is None or change == 0 else (change * direction > 0)})

    for name, label, direction in MEASURES:
        add(name, label, candidate['metrics'].get(name), baseline['metrics'].get(name) if baseline else None, direction)
    mine, theirs = reviewed.get(key) or {}, reviewed.get(baseline['repoId']) if baseline else {}
    add('reviewedCorrectRate', 'Reviewed answers correct', mine.get('correctRate'), (theirs or {}).get('correctRate'), 1)
    add('unsupportedCitations', 'Unsupported citations (reviewed)', mine.get('unsupportedCitations') if mine.get('reviewed') else None,
        (theirs or {}).get('unsupportedCitations') if (theirs or {}).get('reviewed') else None, -1)
    add('generalBanglaBitsPerChar', 'General Bangla bits per character (forgetting check)',
        (candidate.get('runtime') or {}).get('generalBanglaBitsPerChar'),
        ((baseline or {}).get('runtime') or {}).get('generalBanglaBitsPerChar'), -1)
    compared = [r for r in rows if r['better'] is not None]
    primary = next((r for r in rows if r['measure'] == 'reviewedCorrectRate' and r['change'] is not None),
                   next(r for r in rows if r['measure'] == 'allFactsRate'))
    return {'candidate': key, 'baseline': baseline['repoId'] if baseline else None, 'items': report['promptSet']['items'],
            'promptSet': report['promptSet'], 'rows': rows, 'improved': sum(r['better'] for r in compared),
            'worse': sum(not r['better'] for r in compared), 'primary': primary,
            'reviewed': {'candidate': mine.get('reviewed', 0), 'baseline': (theirs or {}).get('reviewed', 0)}}
