"""Reviewed Q&A examples, the family split plan and published versions (Step 15 Phase D)."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from ..base_models.scoring import bangla_ratio
from ..datasets.storage import DatasetError, checksum, storage_path, write_jsonl
from . import sources
from .template import INSUFFICIENT_REPLY, SYSTEM_SHA256, TEMPLATE_VERSION, messages

LIMITS = {'question': 1000, 'answer': 4000, 'excerpt': 12000, 'sourceLabel': 120}
CITATION = re.compile(r'\(Clause:\s*([^()]+?)\s*\)\s*$')
DRAFT_FILE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.jsonl$')
TARGET = {'train': (300, 800), 'insufficientShare': (0.15, 0.25)}
MAX_DRAFTS = 5000


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def squash(text: str) -> str:
    return re.sub(r'\s+', ' ', text).strip().lower()


def fingerprint(question: str, excerpt: str) -> str:
    return hashlib.sha256(f'{squash(question)}\0{sources.normalize(excerpt).strip()}'.encode('utf-8')).hexdigest()


# --- Checks ------------------------------------------------------------------------------------------------

def check(catalog: sources.Catalog, example: dict, plan: dict | None = None) -> dict:
    """Hard errors block saving; warnings are shown to the reviewer.

    Returns {errors, warnings, document, family, split}."""
    errors, warnings = [], []
    for key, limit in LIMITS.items():
        value = example.get(key)
        if not isinstance(value, str) or not value.strip():
            errors.append(f'{key} is required.')
        elif len(value) > limit:
            errors.append(f'{key} is longer than {limit} characters.')
    clauses = example.get('clauses')
    if not isinstance(clauses, list) or not all(isinstance(c, str) and c.strip() and len(c) <= 64 for c in clauses) or len(clauses) > 8:
        errors.append('clauses must be a list of up to 8 clause numbers.')
        clauses = []
    kind = example.get('kind')
    if kind not in ('answered', 'insufficient'):
        errors.append('kind must be answered or insufficient.')
    result = {'errors': errors, 'warnings': warnings, 'document': None, 'family': None, 'split': None}
    if errors:
        return result
    try:
        document, family, _ = catalog.locate(example['excerpt'])
        result.update(document=document.id, family=family)
        split = (plan or {}).get('assignments', {}).get(family, sources.PROPOSED_SPLITS.get(family, 'train'))
        result['split'] = split
        if split == 'excluded':
            errors.append(f'{family} is excluded from the dataset in the split plan.')
    except DatasetError as exc:
        errors.append(str(exc))
    answer = example['answer'].strip()
    if kind == 'insufficient':
        if answer != INSUFFICIENT_REPLY:
            errors.append(f'An insufficient-evidence answer must be exactly "{INSUFFICIENT_REPLY}".')
        if clauses:
            errors.append('An insufficient-evidence example cites no clause.')
    else:
        cited = CITATION.search(answer)
        if not cited:
            errors.append('The answer must end with (Clause: <number>).')
        elif not clauses:
            errors.append('List the clause the answer cites.')
        elif cited[1] not in clauses:
            errors.append(f'The answer cites {cited[1]}, which is not in the clause list.')
        if INSUFFICIENT_REPLY in answer:
            errors.append('An answered example must not contain the insufficient-evidence reply.')
        for clause in clauses:
            number = clause.split('(')[0].strip()
            if number not in example['excerpt'] and number not in example['sourceLabel']:
                warnings.append(f'Clause {clause} appears in neither the excerpt nor its label; check that the excerpt supports it.')
        if bangla_ratio(CITATION.sub('', answer)) < 0.5:
            warnings.append('Less than half of the answer is in Bangla script.')
    return result


# --- Split plan --------------------------------------------------------------------------------------------

def get_plan(conn) -> dict:
    row = conn.execute("SELECT value FROM sft_settings WHERE key='family-splits'").fetchone()
    return row['value'] if row else {'assignments': dict(sources.PROPOSED_SPLITS), 'confirmed': None}


def plan_view(conn, catalog: sources.Catalog) -> dict:
    plan = get_plan(conn)
    counts = {}
    for row in conn.execute('SELECT family, status, kind, count(*) AS n FROM sft_examples GROUP BY 1, 2, 3').fetchall():
        entry = counts.setdefault(row['family'], {'draft': 0, 'approved': 0, 'rejected': 0, 'insufficient': 0})
        entry[row['status']] += row['n']
        if row['kind'] == 'insufficient' and row['status'] == 'approved':
            entry['insufficient'] += row['n']
    families = [{**f, 'split': plan['assignments'].get(f['family'], 'train'),
                 'proposed': sources.PROPOSED_SPLITS.get(f['family'], 'train'),
                 'examples': counts.get(f['family'], {'draft': 0, 'approved': 0, 'rejected': 0, 'insufficient': 0})}
                for f in catalog.families()]
    documents = [{'id': d.id, 'file': d.file, 'label': d.label, 'sha256': d.sha256, 'hasText': d.text is not None}
                 for d in catalog.documents]
    return {'confirmed': plan.get('confirmed'), 'families': families, 'documents': documents}


def save_plan(conn, catalog: sources.Catalog, assignments: dict, confirm: bool, reviewer: str | None) -> dict:
    known = {f['family'] for f in catalog.families()}
    unknown = sorted(set(assignments) - known)
    if unknown:
        raise DatasetError(f'Unknown families: {", ".join(unknown[:5])}.')
    if any(split not in sources.SPLITS for split in assignments.values()):
        raise DatasetError('Each family must be train, validation, test or excluded.')
    full = {f: assignments.get(f, get_plan(conn)['assignments'].get(f, 'train')) for f in known}
    for split in ('train', 'validation', 'test'):
        if split not in full.values():
            raise DatasetError(f'At least one family must be in {split}.')
    if confirm and not (reviewer or '').strip():
        raise DatasetError('Enter your name to confirm the split plan.')
    value = {'assignments': {f: s for f, s in sorted(full.items()) if s != 'train'},
             'confirmed': {'by': reviewer.strip(), 'at': now()} if confirm else None}
    conn.execute("""INSERT INTO sft_settings (key, value) VALUES ('family-splits', %s)
        ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value, updated_at = now()""", (Jsonb(value),))
    return value


# --- Examples ----------------------------------------------------------------------------------------------

def public(row, catalog: sources.Catalog | None = None, plan: dict | None = None) -> dict:
    data = {'id': str(row['id']), 'kind': row['kind'], 'question': row['question'], 'excerpt': row['excerpt'],
            'answer': row['answer'], 'clauses': row['clauses'], 'sourceLabel': row['source_label'],
            'document': row['document'], 'family': row['family'], 'status': row['status'], 'reviews': row['reviews'],
            'draft': row['draft'], 'draftedBy': row['drafted_by'], 'batch': row['batch'], 'revision': row['revision'],
            'edited': any(row['draft'].get(k) != v for k, v in editable(row).items()),
            'createdAt': row['created_at'].isoformat(), 'updatedAt': row['updated_at'].isoformat()}
    if catalog is not None:
        checks = check(catalog, editable(row), plan)
        data.update(checks={'errors': checks['errors'], 'warnings': checks['warnings']}, split=checks['split'])
    return data


def editable(row) -> dict:
    return {'kind': row['kind'], 'question': row['question'], 'excerpt': row['excerpt'], 'answer': row['answer'],
            'clauses': row['clauses'], 'sourceLabel': row['source_label']}


def create(conn, catalog, plan, example: dict, drafted_by: str, batch: str | None):
    example = {k: (v.strip() if isinstance(v, str) else v) for k, v in example.items()}
    result = check(catalog, example, plan)
    if result['errors']:
        raise DatasetError(' '.join(result['errors']))
    draft = {k: example[k] for k in ('kind', 'question', 'excerpt', 'answer', 'clauses', 'sourceLabel')}
    return conn.execute("""INSERT INTO sft_examples (id, kind, question, excerpt, answer, clauses, source_label, document,
            family, fingerprint, draft, drafted_by, batch)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT (fingerprint) DO NOTHING RETURNING *""",
        (uuid4(), draft['kind'], draft['question'], draft['excerpt'], draft['answer'], Jsonb(draft['clauses']),
         draft['sourceLabel'], result['document'], result['family'], fingerprint(draft['question'], draft['excerpt']),
         Jsonb(draft), drafted_by, batch)).fetchone()


def draft_folder(root: Path) -> Path:
    return root / 'sft-drafts'


def list_draft_files(conn, root: Path) -> list[dict]:
    folder = draft_folder(root)
    imported = {r['batch']: r['n'] for r in conn.execute('SELECT batch, count(*) AS n FROM sft_examples GROUP BY batch').fetchall()}
    files = []
    for path in sorted(folder.glob('*.jsonl')) if folder.is_dir() else []:
        if DRAFT_FILE.fullmatch(path.name):
            lines = sum(1 for line in path.open(encoding='utf-8') if line.strip())
            files.append({'file': path.name, 'drafts': lines, 'imported': imported.get(path.name, 0),
                          'sha256': checksum(path)})
    return files


def import_drafts(conn, root: Path, catalog, name: str) -> dict:
    path = draft_folder(root) / name
    if not DRAFT_FILE.fullmatch(name or '') or not path.is_file():
        raise LookupError
    plan = get_plan(conn)
    created, duplicates, problems = 0, 0, []
    lines = [line for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(lines) > MAX_DRAFTS:
        raise DatasetError(f'A draft file may hold at most {MAX_DRAFTS} examples.')
    with conn.transaction():
        for number, line in enumerate(lines, 1):
            try:
                draft = json.loads(line)
                if not isinstance(draft, dict):
                    raise ValueError
            except ValueError:
                problems.append({'line': number, 'error': 'Not a JSON object.'})
                continue
            drafted_by = str(draft.pop('draftedBy', '') or 'unknown')[:120]
            draft.pop('id', None)
            draft.pop('note', None)
            try:
                row = create(conn, catalog, plan, draft, drafted_by, name)
            except DatasetError as exc:
                problems.append({'line': number, 'error': str(exc)[:500]})
                continue
            created += row is not None
            duplicates += row is None
    return {'file': name, 'created': created, 'duplicates': duplicates, 'problems': problems}


def find(conn, example_id, lock=False):
    row = conn.execute('SELECT * FROM sft_examples WHERE id=%s' + (' FOR UPDATE' if lock else ''), (example_id,)).fetchone()
    if not row:
        raise LookupError
    return row


def edit(conn, catalog, example_id: UUID, revision: int, changes: dict):
    with conn.transaction():
        row = find(conn, example_id, lock=True)
        if row['revision'] != revision:
            raise DatasetError('This example changed in another tab. Reload it before saving.')
        updated = {**editable(row), **{k: (v.strip() if isinstance(v, str) else v) for k, v in changes.items()}}
        result = check(catalog, updated, get_plan(conn))
        if result['errors']:
            raise DatasetError(' '.join(result['errors']))
        if updated == editable(row):
            return row
        # Any edit returns the example to review; the original draft stays in `draft`.
        reviews = row['reviews'] + ([{'decision': 'reopened', 'by': None, 'at': now(), 'notes': 'Edited after approval.'}]
                                    if row['status'] == 'approved' else [])
        try:
            return conn.execute("""UPDATE sft_examples SET kind=%s, question=%s, excerpt=%s, answer=%s, clauses=%s,
                source_label=%s, document=%s, family=%s, fingerprint=%s, status='draft', reviews=%s,
                revision=revision+1, updated_at=now() WHERE id=%s RETURNING *""",
                (updated['kind'], updated['question'], updated['excerpt'], updated['answer'], Jsonb(updated['clauses']),
                 updated['sourceLabel'], result['document'], result['family'],
                 fingerprint(updated['question'], updated['excerpt']), Jsonb(reviews), example_id)).fetchone()
        except Exception as exc:
            if 'fingerprint' in str(exc):
                raise DatasetError('Another example already has this question and excerpt.') from None
            raise


def review(conn, catalog, example_id: UUID, revision: int, decision: str, reviewer: str, notes: str | None):
    if not reviewer.strip():
        raise DatasetError('Enter your name as the reviewer.')
    with conn.transaction():
        row = find(conn, example_id, lock=True)
        if row['revision'] != revision:
            raise DatasetError('This example changed in another tab. Reload it before reviewing.')
        if decision == 'approve':
            result = check(catalog, editable(row), get_plan(conn))
            if result['errors']:
                raise DatasetError('Fix these before approving: ' + ' '.join(result['errors']))
        status = {'approve': 'approved', 'reject': 'rejected', 'reopen': 'draft'}[decision]
        entry = {'decision': status if decision != 'reopen' else 'reopened', 'by': reviewer.strip(), 'at': now(),
                 'notes': (notes or '').strip() or None, 'edited': any(row['draft'].get(k) != v for k, v in editable(row).items())}
        return conn.execute("""UPDATE sft_examples SET status=%s, reviews=reviews || %s::jsonb, revision=revision+1,
            updated_at=now() WHERE id=%s RETURNING *""", (status, Jsonb([entry]), example_id)).fetchone()


def summary(conn, catalog) -> dict:
    plan = get_plan(conn)
    counts = Counter()
    for row in conn.execute('SELECT * FROM sft_examples').fetchall():
        split = plan['assignments'].get(row['family'], 'train')
        counts[(split, row['status'], row['kind'])] += 1
    splits = {}
    for split in sources.SPLITS:
        approved = counts[(split, 'approved', 'answered')] + counts[(split, 'approved', 'insufficient')]
        splits[split] = {'approved': approved, 'approvedInsufficient': counts[(split, 'approved', 'insufficient')],
                         'draft': counts[(split, 'draft', 'answered')] + counts[(split, 'draft', 'insufficient')],
                         'rejected': counts[(split, 'rejected', 'answered')] + counts[(split, 'rejected', 'insufficient')],
                         'insufficientShare': round(counts[(split, 'approved', 'insufficient')] / approved, 3) if approved else None}
    return {'splits': splits, 'target': TARGET, 'planConfirmed': plan.get('confirmed') is not None}


# --- Publication -------------------------------------------------------------------------------------------

def publish(conn, root: Path, catalog, reviewer: str, note: str | None) -> dict:
    """Write approved examples to an immutable version, split by family."""
    if not reviewer.strip():
        raise DatasetError('Enter your name to publish.')
    with conn.transaction():
        conn.execute('LOCK TABLE sft_examples IN SHARE MODE')
        plan = get_plan(conn)
        if not plan.get('confirmed'):
            raise DatasetError('Confirm the family split plan before publishing.')
        rows = conn.execute("SELECT * FROM sft_examples WHERE status='approved' ORDER BY family, created_at, id").fetchall()
        records = {'train': [], 'validation': [], 'test': []}
        questions = {}
        for row in rows:
            result = check(catalog, editable(row), plan)
            if result['errors']:
                raise DatasetError(f"Approved example {row['id']} no longer passes its checks: {' '.join(result['errors'])}")
            split = result['split']
            if split == 'excluded':
                continue
            key = squash(row['question'])
            if questions.setdefault(key, split) != split:  # The same question must not cross splits.
                raise DatasetError(f"The question \"{row['question'][:80]}\" appears in both {questions[key]} and {split}.")
            document = catalog.document(result['document'])
            last = row['reviews'][-1]
            records[split].append({
                'id': str(row['id']), 'split': split, 'kind': row['kind'], 'family': result['family'],
                'question': row['question'], 'excerpt': row['excerpt'], 'answer': row['answer'], 'clauses': row['clauses'],
                'sourceLabel': row['source_label'],
                'sourceRevision': {'document': document.id, 'file': document.file, 'sha256': document.sha256},
                'messages': messages(row['source_label'], row['excerpt'], row['question'], row['answer']),
                'provenance': {'draftedBy': row['drafted_by'], 'batch': row['batch'], 'reviewedBy': last['by'],
                               'reviewedAt': last['at'], 'editedByReviewer': last.get('edited', False)}})
        if not records['train'] or not records['validation']:
            raise DatasetError('Approve at least one training and one validation example before publishing.')
        families = {split: sorted({r['family'] for r in items}) for split, items in records.items()}
        overlap = set(families['train']) & (set(families['validation']) | set(families['test']))
        if overlap or set(families['validation']) & set(families['test']):
            raise DatasetError('A family appears in more than one split.')
        version = conn.execute('SELECT COALESCE(MAX(version), 0) + 1 AS v FROM sft_versions').fetchone()['v']
        version_id = uuid4()
        key = f'sft/versions/{version_id}'
        final = storage_path(root, key)
        staging = final.parent / f'.tmp-{version_id}'
        staging.mkdir(parents=True)
        try:
            artifacts = {}
            for split, items in records.items():
                write_jsonl(staging / f'{split}.jsonl', items)
                kinds = Counter(r['kind'] for r in items)
                artifacts[split] = {'filename': f'{split}.jsonl', 'sha256': checksum(staging / f'{split}.jsonl'),
                                    'examples': len(items), 'insufficient': kinds['insufficient'],
                                    'insufficientShare': round(kinds['insufficient'] / len(items), 3) if items else None,
                                    'families': families[split]}
            manifest = {'id': str(version_id), 'version': version, 'createdAt': now(), 'publishedBy': reviewer.strip(),
                        'note': (note or '').strip() or None, 'templateVersion': TEMPLATE_VERSION,
                        'systemSha256': SYSTEM_SHA256, 'splitPlan': plan,
                        'sources': [{'id': d.id, 'file': d.file, 'sha256': d.sha256} for d in catalog.documents],
                        'splits': artifacts,
                        'warnings': [w for w in [
                            None if records['test'] else 'No final-test examples yet; add them before the final evaluation.',
                            None if len(records['train']) >= TARGET['train'][0] else
                            f"{len(records['train'])} training examples; the pilot target is {TARGET['train'][0]}–{TARGET['train'][1]}."] if w]}
            (staging / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
            for path in staging.iterdir():
                os.chmod(path, 0o444)
            staging.rename(final)
            row = conn.execute('INSERT INTO sft_versions (id, version, storage_key, manifest) VALUES (%s,%s,%s,%s) RETURNING *',
                               (version_id, version, key, Jsonb(manifest))).fetchone()
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            if final.exists() and not conn.closed:
                shutil.rmtree(final, ignore_errors=True)
            raise
    return row


def verify_version(root: Path, row) -> Path:
    directory = storage_path(root, row['storage_key'])
    for split, entry in row['manifest']['splits'].items():
        path = directory / entry['filename']
        if not path.is_file() or checksum(path) != entry['sha256']:
            raise DatasetError(f'Dataset version {row["version"]} {split} file changed after publication.')
    return directory
