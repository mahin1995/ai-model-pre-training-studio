"""Zero-shot bake-off of imported base models on a frozen prompt set (Step 15 Phase C).

Used by the bake-off job (UI) and scripts/bakeoff.py (terminal). Every model
must have a confirmed license and pass a full file re-hash before it is loaded.
Generation runs offline in the training runtime with greedy decoding. Outputs,
per-item scores and a review sheet are written under
<data>/assessments/bakeoff/<run>/; they contain source text and stay local.
"""
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from ..datasets.storage import DatasetError
from ..training.runtime import BACKEND, child_environment
from . import scoring, store
from .importer import Cancelled

RUN = re.compile(r'^\d{8}T\d{6}Z$')
PROMPT_FILE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.json$')


def runs_folder(root: Path) -> Path:
    return root / 'assessments' / 'bakeoff'


def prompt_sets_folder(root: Path) -> Path:
    return root / 'prompt-sets'


def list_prompt_sets(root: Path) -> list[dict]:
    """Prompt sets are JSON files in <data>/prompt-sets/ with name, version and items."""
    folder = prompt_sets_folder(root)
    found = []
    for path in sorted(folder.glob('*.json')) if folder.is_dir() else []:
        if not PROMPT_FILE.fullmatch(path.name):
            continue
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            items = data['items']
            found.append({'file': path.name, 'name': data['name'], 'version': data['version'], 'items': len(items),
                          'answered': sum(i.get('kind') != 'insufficient' for i in items),
                          'insufficient': sum(i.get('kind') == 'insufficient' for i in items),
                          'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        except (OSError, ValueError, KeyError, TypeError):
            found.append({'file': path.name, 'error': 'Not a readable prompt set.'})
    return found


def prompt_set_path(root: Path, name: str) -> Path:
    path = prompt_sets_folder(root) / name
    if not PROMPT_FILE.fullmatch(name or '') or not path.is_file():
        raise DatasetError('Prompt set not found. Put prompt sets in the data/prompt-sets folder.')
    return path


def new_run_id(root: Path) -> str:
    moment = datetime.now(timezone.utc)
    while (runs_folder(root) / moment.strftime('%Y%m%dT%H%M%SZ')).exists():
        moment += timedelta(seconds=1)  # Two runs started within one second.
    return moment.strftime('%Y%m%dT%H%M%SZ')


def generate(python: Path, request_path: Path, report, total: int, outputs: Path):
    """Run generate_process, reporting answered items. report() may raise Cancelled."""
    from ..tokenizers.jobs import stop_child
    command = [str(python), '-m', 'app.base_models.generate_process', str(request_path)]
    process = subprocess.Popen(command, cwd=BACKEND, env=child_environment(), stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, start_new_session=os.name == 'posix')
    deadline = time.monotonic() + 7200
    try:
        while True:
            try:
                output, _ = process.communicate(timeout=1)
                break
            except subprocess.TimeoutExpired:
                pass
            if time.monotonic() > deadline:
                raise DatasetError('Generation took longer than two hours and was stopped.')
            done = sum(1 for _ in outputs.open(encoding='utf-8')) if outputs.exists() else 0
            report('generating', itemsDone=done, itemsTotal=total)
    finally:
        if process.poll() is None:
            stop_child(process)
    return process.returncode, output


REGRESSION_FILE = Path(__file__).with_name('general_bangla_v1.txt')


def regression_passages() -> tuple[list[str], str]:
    data = REGRESSION_FILE.read_bytes()
    passages = [p.strip() for p in data.decode('utf-8').split('\n\n') if p.strip()]
    return passages, hashlib.sha256(data).hexdigest()


def adapter_key(repo_id: str, run_id, step: int) -> str:
    """Report key for a fine-tuned candidate, e.g. Qwen/Qwen3-1.7B+lora-1a2b3c4d-s24."""
    return f'{repo_id}+lora-{str(run_id)[:8]}-s{step}'


def resolve_candidates(conn, root: Path, model_ids, adapter_ids, verify=False) -> list[dict]:
    """Base models and fine-tuned checkpoints to compare. With verify, adapter files are re-hashed."""
    from ..sft import finetune  # Imported here to avoid an import cycle.
    found = []
    for model_id in model_ids:
        row = store.find(conn, model_id)
        if row['license_status'] != 'confirmed':
            raise DatasetError(f"Confirm the license of {row['repo_id']} before using it.")
        found.append({'key': row['repo_id'], 'base': row, 'adapter': None})
    for checkpoint_id in adapter_ids:
        checkpoint = conn.execute(
            'SELECT c.*, r.name AS run_name, r.base_model_id FROM finetune_checkpoints c '
            'JOIN finetune_runs r ON r.id = c.run_id WHERE c.id=%s', (checkpoint_id,)).fetchone()
        if not checkpoint:
            raise DatasetError('Fine-tuned checkpoint not found (it may have been pruned or deleted).')
        row = store.find(conn, checkpoint['base_model_id'])
        if row['license_status'] != 'confirmed':
            raise DatasetError(f"Confirm the license of {row['repo_id']} before using it.")
        adapter = {'runId': str(checkpoint['run_id']), 'runName': checkpoint['run_name'], 'step': checkpoint['step'],
                   'checkpointId': str(checkpoint['id']), 'validationLoss': checkpoint['validation_loss'],
                   'adapterSha256': checkpoint['manifest']['files']['adapter_model.safetensors']['sha256']}
        if verify:
            adapter['folder'] = str(finetune.verify_checkpoint(root, checkpoint))
        found.append({'key': adapter_key(row['repo_id'], checkpoint['run_id'], checkpoint['step']), 'base': row,
                      'adapter': adapter})
    if not found:
        raise DatasetError('Choose at least one base model or fine-tuned checkpoint.')
    if len({c['key'] for c in found}) != len(found):
        raise DatasetError('Each candidate can be chosen once.')
    return found


def run_bakeoff(conn, root: Path, prompt_file: str, model_ids: list[str], max_new_tokens: int, python: Path,
                report=lambda *a, **k: None, run_id: str | None = None, generator=generate, adapter_ids=(),
                prompt_path: Path | None = None, create_run: bool = False, extra: dict | None = None) -> dict:
    """Generate and score answers for each candidate. Returns {runId, models: [...]}.

    Candidates are base models and fine-tuned checkpoints (base + LoRA adapter), all with
    the same prompts and greedy decoding. With run_id, candidates are added to an earlier
    run (same prompt set and limit) and ones already in it are skipped; with create_run,
    run_id may also name a run that does not exist yet (the final test fixes its id up
    front). report(stage, **progress) may raise Cancelled.
    """
    source = prompt_path or prompt_set_path(root, prompt_file)
    prompt_bytes = source.read_bytes()
    prompt_set = json.loads(prompt_bytes)
    prompt_hash = hashlib.sha256(prompt_bytes).hexdigest()
    items = {item['id']: item for item in prompt_set['items']}
    candidates = resolve_candidates(conn, root, model_ids, adapter_ids)
    passages, regression_hash = regression_passages()

    requested = run_id is not None
    run_id = run_id or new_run_id(root)
    if not RUN.fullmatch(run_id):
        raise DatasetError('Bake-off run not found.')
    run = runs_folder(root) / run_id
    existing = (run / 'report.json').is_file()
    if requested and not existing and not create_run:
        raise DatasetError('Bake-off run not found.')
    entry_report = {'promptSet': {'path': f'prompt-sets/{source.name}', 'sha256': prompt_hash, 'name': prompt_set['name'],
                                  'version': prompt_set['version'], 'items': len(items)},
                    'maxNewTokens': max_new_tokens, 'models': [],
                    'regression': {'file': REGRESSION_FILE.name, 'sha256': regression_hash, 'passages': len(passages)},
                    **(extra or {})}
    if existing:
        earlier = json.loads((run / 'report.json').read_text(encoding='utf-8'))
        if earlier['promptSet']['sha256'] != prompt_hash or earlier['maxNewTokens'] != max_new_tokens:
            raise DatasetError('That run used a different prompt set or token limit. Start a new run.')
        entry_report = {**earlier, 'models': [m for m in earlier['models'] if 'error' not in m]}
    else:
        shutil.rmtree(run, ignore_errors=True)  # A folder without a report is an unfinished first attempt.
        run.mkdir(parents=True)
        shutil.copyfile(source, run / 'prompt-set.json')  # The review screen reads this copy.

    def save():
        write_review_sheet(run, items, entry_report)
        temporary = run / 'report.json.tmp'
        temporary.write_text(json.dumps(entry_report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.replace(temporary, run / 'report.json')

    done = {m['repoId'] for m in entry_report['models']}
    pending = [c for c in candidates if c['key'] not in done]
    results = []
    try:
        for index, candidate in enumerate(pending):
            row, key = candidate['base'], candidate['key']
            common = {'runId': run_id, 'model': key, 'modelIndex': index + 1, 'models': len(pending)}
            report('verifying', **common)
            directory, _ = store.verified_model(conn, root, row['id'])
            adapter = None
            if candidate['adapter']:
                adapter = resolve_candidates(conn, root, [], [candidate['adapter']['checkpointId']], verify=True)[0]['adapter']
            folder = run / key.split('/')[-1]
            shutil.rmtree(folder, ignore_errors=True)
            folder.mkdir()
            request = {'runDirectory': str(folder), 'modelDirectory': str(directory), 'maxNewTokens': max_new_tokens,
                       'items': [{'id': i['id'], 'messages': i['messages']} for i in items.values()],
                       'banglaSamples': [i['question'] for i in items.values()] + [prompt_set['insufficientReply']],
                       'englishSamples': sorted({i['messages'][1]['content'] for i in items.values()}),
                       'regressionPassages': passages}
            if adapter:
                request['adapterDirectory'] = adapter.pop('folder')
            (folder / 'request.json').write_text(json.dumps(request, ensure_ascii=False), encoding='utf-8')
            try:
                code, output = generator(python, folder / 'request.json',
                                         lambda stage, **p: report(stage, **common, **p), len(items), folder / 'outputs.jsonl')
            except BaseException:
                shutil.rmtree(folder, ignore_errors=True)
                raise
            identity = {'repoId': key, 'revision': row['revision'], 'id': str(row['id'])}
            if adapter:
                identity.update(baseRepoId=row['repo_id'], adapter=adapter)
            if code:
                tail = (output.strip().splitlines() or ['no output'])[-1][:500]
                entry = {**identity, 'error': tail}
            else:
                report('scoring', **common)
                outputs = [json.loads(line) for line in (folder / 'outputs.jsonl').read_text(encoding='utf-8').splitlines()]
                scores = [scoring.score(items[r['id']], r, prompt_set['insufficientReply']) for r in outputs]
                (folder / 'scores.json').write_text(json.dumps(scores, ensure_ascii=False, indent=1), encoding='utf-8')
                summary = json.loads((folder / 'summary.json').read_text(encoding='utf-8'))
                entry = {**identity, 'chatTemplateSha256': row['manifest']['chatTemplateSha256'], 'runtime': summary,
                         'metrics': scoring.aggregate(scores)}
            entry_report['models'] = [m for m in entry_report['models'] if m['repoId'] != key] + [entry]
            results.append(entry)
            save()
    except BaseException:
        if not existing and not entry_report['models']:
            shutil.rmtree(run, ignore_errors=True)  # Nothing finished: leave no empty run behind.
        raise
    if not results and not existing:
        shutil.rmtree(run, ignore_errors=True)
    elif not (run / 'report.json').exists():
        save()
    return {'runId': run_id, 'models': [{k: m.get(k) for k in ('repoId', 'revision', 'error', 'metrics')} for m in results],
            'skipped': sorted(c['key'] for c in candidates if c['key'] in done)}


def write_review_sheet(run: Path, items: dict, report: dict):
    """One row per model and item, with empty columns for the human reviewer."""
    with (run / 'review-sheet.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['model', 'item', 'kind', 'clause', 'question', 'expected', 'output', 'auto_fact_recall',
                         'auto_cited', 'auto_abstained', 'correct (y/n/partial)', 'clause_supported (y/n)',
                         'bangla_quality (1-5)', 'notes'])
        for model in report['models']:
            if 'error' in model:
                continue
            folder = run / model['repoId'].split('/')[-1]
            outputs = {r['id']: r for r in map(json.loads, (folder / 'outputs.jsonl').read_text(encoding='utf-8').splitlines())}
            for score in json.loads((folder / 'scores.json').read_text(encoding='utf-8')):
                item = items[score['id']]
                writer.writerow([model['repoId'], item['id'], item['kind'], item['clause'], item['question'], item['expected'],
                                 outputs[item['id']]['output'], score.get('factRecall', ''), score.get('cited', ''),
                                 score['abstained'], '', '', '', ''])
