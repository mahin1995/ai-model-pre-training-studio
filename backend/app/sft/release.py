"""Release packages for fine-tuned adapters (Step 15 Phase F).

A package is self-contained except for the base weights, which it references by
repository, revision and per-file SHA-256 (they are large and have their own
license). It holds the adapter, tokenizer and chat-template files, the dataset
version manifest, training lineage and metrics, evaluation reports with the
base-versus-adapter comparison, recorded sample outputs, a model card and known
limitations. Verification unpacks the zip into an empty folder, re-checks every
hash, finds the base weights by hash and regenerates the recorded samples, which
must match exactly.
"""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4
import zipfile

from psycopg.types.json import Jsonb

from ..base_models import bakeoff, store as base_store
from ..datasets.storage import DatasetError, checksum, storage_path
from . import evaluation, finetune, store as sft_store

SAMPLES = 5
SAMPLE_TOKENS = 256
WEIGHTS = ('.safetensors', 'model.safetensors.index.json')


def release_key(release_id) -> str:
    return f'releases/{release_id}'


def public(row) -> dict:
    return {'id': str(row['id']), 'name': row['name'], 'status': row['status'],
            'checkpointId': str(row['checkpoint_id']) if row['checkpoint_id'] else None, 'request': row['request'],
            'manifest': row['manifest'], 'verification': row['verification'], 'error': row['error'],
            'createdBy': row['created_by'], 'createdAt': row['created_at'].isoformat()}


def find(conn, release_id):
    row = conn.execute('SELECT * FROM releases WHERE id=%s', (release_id,)).fetchone()
    if not row:
        raise LookupError
    return row


def checkpoint_row(conn, checkpoint_id):
    row = conn.execute('''SELECT c.*, r.name AS run_name, r.base_model_id, r.sft_version_id, r.config, r.config_sha256,
        r.lineage, r.result AS run_result, r.storage_key AS run_key FROM finetune_checkpoints c
        JOIN finetune_runs r ON r.id = c.run_id WHERE c.id=%s''', (checkpoint_id,)).fetchone()
    if not row:
        raise DatasetError('Fine-tuned checkpoint not found (it may have been pruned or deleted).')
    return row


def run_report(root: Path, run_id: str) -> tuple[dict, dict]:
    folder = bakeoff.runs_folder(root) / run_id
    if not bakeoff.RUN.fullmatch(run_id) or not (folder / 'report.json').is_file():
        raise DatasetError(f'Evaluation run {run_id} not found.')
    reviews = folder / 'reviews.json'
    return (json.loads((folder / 'report.json').read_text(encoding='utf-8')),
            json.loads(reviews.read_text(encoding='utf-8')) if reviews.is_file() else {})


def create(conn, root: Path, name: str, checkpoint_id, run_ids: list[str], limitations: str, created_by: str) -> tuple[dict, dict]:
    """Validate inputs and queue the build. Returns (release row, job row)."""
    from ..base_models import jobs
    if not created_by.strip():
        raise DatasetError('Enter your name to create a release.')
    if not limitations.strip():
        raise DatasetError('Write the known limitations; they are part of the release.')
    checkpoint = checkpoint_row(conn, checkpoint_id)
    base = base_store.find(conn, checkpoint['base_model_id'])
    if base['license_status'] != 'confirmed':
        raise DatasetError(f"Confirm the license of {base['repo_id']} before releasing an adapter for it.")
    key = bakeoff.adapter_key(base['repo_id'], checkpoint['run_id'], checkpoint['step'])
    for run_id in run_ids:
        report, _ = run_report(root, run_id)
        if not any(m['repoId'] == key and not m.get('error') for m in report['models']):
            raise DatasetError(f'Evaluation run {run_id} does not include this checkpoint. Add it to a bake-off first.')
    release_id = uuid4()
    request = {'checkpointId': str(checkpoint_id), 'candidate': key, 'evaluationRuns': run_ids,
               'limitations': limitations.strip()}
    with conn.transaction():
        row = conn.execute('''INSERT INTO releases (id, name, status, checkpoint_id, request, storage_key, created_by)
            VALUES (%s,%s,'building',%s,%s,%s,%s) RETURNING *''', (release_id, name.strip(), checkpoint_id, Jsonb(request),
                                                                     release_key(release_id), created_by.strip())).fetchone()
        job = jobs.enqueue(conn, 'release', {'releaseId': str(release_id)})
    return row, job


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def percent(value):
    return '—' if value is None else (f'{value:.1%}' if isinstance(value, float) and abs(value) <= 1 else str(value))


def report_markdown(name: str, key: str, comparisons: list[dict]) -> str:
    lines = [f'# Evaluation report: {name}', '', f'Candidate: `{key}`', '']
    if not comparisons:
        lines += ['No evaluation run was included. Fine-tuning has not been compared with the zero-shot baseline.', '']
    for comparison in comparisons:
        final = ' (final test)' if comparison.get('finalTest') else ''
        lines += [f"## {comparison['promptSet']['name']} v{comparison['promptSet']['version']}{final} — run {comparison['runId']}", '',
                  f"{comparison['items']} items. Baseline: `{comparison['baseline'] or 'not in this run'}`. "
                  f"Reviewed answers: candidate {comparison['reviewed']['candidate']}, baseline {comparison['reviewed']['baseline']}.", '',
                  '| Measure | Zero-shot base | Fine-tuned | Change |', '| --- | --- | --- | --- |']
        for row in comparison['rows']:
            change = '—' if row['change'] is None else f"{row['change']:+.3f}" + (' (better)' if row['better'] else ' (worse)' if row['better'] is False else '')
            lines.append(f"| {row['label']} | {percent(row['baseline'])} | {percent(row['candidate'])} | {change} |")
        primary = comparison['primary']
        if comparison['baseline'] and primary['change'] is not None:
            verdict = 'beat' if primary['better'] else 'did not beat'
            lines += ['', f"**Fine-tuning {verdict} the zero-shot baseline on {primary['label'].lower()}: "
                          f"{percent(primary['baseline'])} → {percent(primary['candidate'])} ({primary['change']:+.3f}).** "
                          f"Better on {comparison['improved']} measure{'' if comparison['improved'] == 1 else 's'}, worse on {comparison['worse']}."]
            if primary['measure'] != 'reviewedCorrectRate':
                lines.append('Answers were not reviewed by a person in this run, so this uses the automatic fact screen.')
        lines.append('')
    return '\n'.join(lines)


def model_card(name, base, checkpoint, version, key, limitations, samples_count) -> str:
    license_info = base['manifest']['license']
    return f'''# {name}

A LoRA adapter for `{base['repo_id']}` at revision `{base['revision']}`, fine-tuned for answering
Bangla questions from a supplied aviation-manual excerpt, citing the clause, and replying
`প্রদত্ত অংশে এই প্রশ্নের উত্তর নেই।` when the excerpt has no answer.

- Candidate key: `{key}`
- Training run: {checkpoint['run_name']} (`{checkpoint['run_id']}`), checkpoint step {checkpoint['step']}, validation loss {checkpoint['validation_loss']}
- Dataset: Q&A version {version['version']} (`{version['id']}`), template `{version['manifest'].get('templateVersion')}`
- Base license: {license_info.get('id') or license_info.get('name')} (confirmed for {(base['license_confirmation'] or {}).get('usage')})

## Contents

- `adapter/`: adapter weights and configuration.
- `tokenizer/`: the base tokenizer, configuration and chat template (no weights).
- `base-model.json`: the base weights to download separately, with SHA-256 for every file.
- `dataset.json`, `training.json`, `metrics.jsonl`: dataset version, run configuration, lineage and training metrics.
- `evaluation/`: bake-off and final-test reports and `REPORT.md`, the comparison with the zero-shot base.
- `samples.json`: {samples_count} recorded greedy outputs; the studio's release check regenerates them.
- `manifest.json`: SHA-256 for every file in this package.

## Loading

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("<folder with base weights + tokenizer/>", dtype="bfloat16")
model = PeftModel.from_pretrained(base, "adapter")
tokenizer = AutoTokenizer.from_pretrained("tokenizer")
# Build prompts with tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False)
# using the system prompt and user turn from samples.json; decode greedily.
```

## Known limitations

{limitations}

- Trained on a few hundred examples from a small set of manuals; answers outside those sources are not reliable.
- Always check the cited clause against the manual. The model can produce fluent but unsupported answers.
'''


def generate_samples(python, directory: Path, adapter: Path, items: list[dict], folder: Path, report, generator) -> list[dict]:
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    request = {'runDirectory': str(folder), 'modelDirectory': str(directory), 'adapterDirectory': str(adapter),
               'maxNewTokens': SAMPLE_TOKENS, 'items': [{'id': i['id'], 'messages': i['messages']} for i in items]}
    (folder / 'request.json').write_text(json.dumps(request, ensure_ascii=False), encoding='utf-8')
    code, output = generator(python, folder / 'request.json', report, len(items), folder / 'outputs.jsonl')
    if code:
        raise DatasetError('Sample generation failed: ' + (output.strip().splitlines() or ['no output'])[-1][:400])
    return [json.loads(line) for line in (folder / 'outputs.jsonl').read_text(encoding='utf-8').splitlines()]


def build(conn, root: Path, release_id, python: Path, report, generator=None) -> dict:
    generator = generator or bakeoff.generate
    row = find(conn, release_id)
    final = storage_path(root, row['storage_key'])
    staging = final.parent / f'.tmp-{release_id}'
    try:
        request = row['request']
        report('verifying')
        checkpoint = checkpoint_row(conn, request['checkpointId'])
        adapter_dir = finetune.verify_checkpoint(root, checkpoint)
        base_dir, base = base_store.verified_model(conn, root, checkpoint['base_model_id'])
        version = conn.execute('SELECT * FROM sft_versions WHERE id=%s', (checkpoint['sft_version_id'],)).fetchone()
        dataset_dir = sft_store.verify_version(root, version)
        shutil.rmtree(staging, ignore_errors=True)
        package = staging / 'package'
        (package / 'adapter').mkdir(parents=True)
        for name in ('adapter_model.safetensors', 'adapter_config.json'):
            shutil.copyfile(adapter_dir / name, package / 'adapter' / name)
        (package / 'tokenizer').mkdir()
        for name in base['manifest']['files']:
            if not name.endswith(WEIGHTS) and name != 'README.md':
                shutil.copyfile(base_dir / name, package / 'tokenizer' / name)
        write_json(package / 'base-model.json', {
            'repoId': base['repo_id'], 'revision': base['revision'], 'files': base['manifest']['files'],
            'chatTemplateSha256': base['manifest']['chatTemplateSha256'], 'license': base['manifest']['license'],
            'licenseConfirmation': base['license_confirmation'], 'architecture': base['manifest']['architecture']})
        write_json(package / 'dataset.json', {'id': str(version['id']), 'version': version['version'], 'manifest': version['manifest']})
        write_json(package / 'training.json', {
            'runId': str(checkpoint['run_id']), 'runName': checkpoint['run_name'], 'config': checkpoint['config'],
            'configSha256': checkpoint['config_sha256'], 'lineage': checkpoint['lineage'], 'runResult': checkpoint['run_result'],
            'checkpoint': {'id': str(checkpoint['id']), 'step': checkpoint['step'], 'epoch': checkpoint['epoch'],
                           'trainLoss': checkpoint['train_loss'], 'validationLoss': checkpoint['validation_loss'],
                           'files': checkpoint['manifest']['files']}})
        metrics = storage_path(root, checkpoint['run_key']) / 'metrics.jsonl'
        if metrics.is_file():
            shutil.copyfile(metrics, package / 'metrics.jsonl')

        comparisons = []
        for run_id in request['evaluationRuns']:
            run, reviews = run_report(root, run_id)
            write_json(package / 'evaluation' / run_id / 'report.json', run)
            write_json(package / 'evaluation' / run_id / 'reviews.json', reviews)
            comparison = evaluation.compare(run, reviews, request['candidate'])
            if comparison:
                comparisons.append({**comparison, 'runId': run_id, 'finalTest': bool(run.get('finalTest'))})
        write_json(package / 'evaluation' / 'comparison.json', comparisons)
        (package / 'evaluation' / 'REPORT.md').write_text(report_markdown(row['name'], request['candidate'], comparisons), encoding='utf-8')

        validation = [json.loads(line) for line in (dataset_dir / 'validation.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
        items = [{'id': r['id'], 'messages': r['messages'][:-1], 'reference': r['messages'][-1]['content']} for r in validation[:SAMPLES]]
        outputs = generate_samples(python, base_dir, adapter_dir, items, staging / 'samples-run',
                                   lambda stage, **p: report('samples', **p), generator)
        by_id = {o['id']: o for o in outputs}
        write_json(package / 'samples.json', {'decoding': {'greedy': True, 'maxNewTokens': SAMPLE_TOKENS, 'thinking': False},
                                              'items': [{**i, 'output': by_id[i['id']]['output'],
                                                         'outputTokens': by_id[i['id']]['outputTokens']} for i in items]})
        shutil.rmtree(staging / 'samples-run')
        (package / 'README.md').write_text(model_card(row['name'], base, checkpoint, version, request['candidate'],
                                                      request['limitations'], len(items)), encoding='utf-8')
        report('packaging')
        files = {p.relative_to(package).as_posix(): {'sizeBytes': p.stat().st_size, 'sha256': checksum(p)}
                 for p in sorted(package.rglob('*')) if p.is_file()}
        manifest = {'schemaVersion': 1, 'releaseId': str(release_id), 'name': row['name'], 'candidate': request['candidate'],
                    'createdBy': row['created_by'], 'createdAt': datetime.now(timezone.utc).isoformat(),
                    'baseModel': {'repoId': base['repo_id'], 'revision': base['revision']},
                    'datasetVersion': version['version'], 'files': files,
                    'comparisons': [{k: c[k] for k in ('runId', 'finalTest', 'baseline', 'primary', 'improved', 'worse')}
                                    for c in comparisons]}
        write_json(package / 'manifest.json', manifest)
        with zipfile.ZipFile(staging / 'release.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(package.rglob('*')):
                if path.is_file():
                    archive.write(path, path.relative_to(package).as_posix())
        manifest['zip'] = {'sizeBytes': (staging / 'release.zip').stat().st_size, 'sha256': checksum(staging / 'release.zip')}
        shutil.rmtree(final, ignore_errors=True)
        staging.rename(final)
        conn.execute("UPDATE releases SET status='ready', manifest=%s, error=NULL WHERE id=%s", (Jsonb(manifest), release_id))
        return {'releaseId': str(release_id), 'files': len(files), 'zipBytes': manifest['zip']['sizeBytes']}
    except BaseException as exc:
        shutil.rmtree(staging, ignore_errors=True)
        message = (str(exc) if isinstance(exc, DatasetError) else 'The build was cancelled or interrupted. Retry it.'
                   if type(exc).__name__ in ('Cancelled', 'Interrupted') else 'The release could not be built.')
        conn.execute("UPDATE releases SET status='failed', error=%s WHERE id=%s", (message, release_id))
        raise


def verify(conn, root: Path, release_id, python: Path, report, generator=None) -> dict:
    """Restore the package in an empty folder and reproduce its recorded samples."""
    generator = generator or bakeoff.generate
    row = find(conn, release_id)
    if row['status'] != 'ready':
        raise DatasetError('Only a ready release can be checked.')
    folder = storage_path(root, row['storage_key'])
    workspace = folder.parent / f'.verify-{release_id}'
    shutil.rmtree(workspace, ignore_errors=True)
    try:
        report('verifying')
        zip_path = folder / 'release.zip'
        if not zip_path.is_file() or checksum(zip_path) != row['manifest']['zip']['sha256']:
            raise DatasetError('release.zip is missing or changed after it was built.')
        package = workspace / 'package'
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.namelist():
                target = (package / member).resolve()
                if not target.is_relative_to(package.resolve()):
                    raise DatasetError('The package contains an unsafe path.')
            archive.extractall(package)
        manifest = json.loads((package / 'manifest.json').read_text(encoding='utf-8'))
        present = {p.relative_to(package).as_posix() for p in package.rglob('*') if p.is_file()} - {'manifest.json'}
        if present != set(manifest['files']):
            raise DatasetError('The package has missing or extra files.')
        for name, entry in manifest['files'].items():
            if checksum(package / name) != entry['sha256']:
                raise DatasetError(f'{name} does not match the package manifest.')
        reference = json.loads((package / 'base-model.json').read_text(encoding='utf-8'))
        base = conn.execute('SELECT * FROM base_models WHERE repo_id=%s AND revision=%s',
                            (reference['repoId'], reference['revision'])).fetchone()
        if not base:
            raise DatasetError(f"Import {reference['repoId']} at revision {reference['revision'][:12]} to check this release.")
        base_dir = base_store.verify_files(root, base)
        if {n: e['sha256'] for n, e in base['manifest']['files'].items()} != {n: e['sha256'] for n, e in reference['files'].items()}:
            raise DatasetError('The imported base model files differ from the ones the release references.')
        model = workspace / 'model'
        shutil.copytree(package / 'tokenizer', model)
        for name in reference['files']:
            if name.endswith(WEIGHTS):
                os.symlink(base_dir / name, model / name)
        samples = json.loads((package / 'samples.json').read_text(encoding='utf-8'))
        outputs = {o['id']: o for o in generate_samples(python, model, package / 'adapter', samples['items'], workspace / 'run',
                                                        lambda stage, **p: report('samples', **p), generator)}
        mismatches = [{'id': i['id'], 'recorded': i['output'][:200], 'regenerated': outputs[i['id']]['output'][:200]}
                      for i in samples['items'] if outputs[i['id']]['output'] != i['output']]
        result = {'passed': not mismatches, 'samples': len(samples['items']),
                  'matched': len(samples['items']) - len(mismatches), 'mismatches': mismatches[:3],
                  'files': len(manifest['files']), 'checkedAt': datetime.now(timezone.utc).isoformat()}
    except DatasetError as exc:
        result = {'passed': False, 'error': str(exc), 'checkedAt': datetime.now(timezone.utc).isoformat()}
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
    conn.execute('UPDATE releases SET verification=%s WHERE id=%s', (Jsonb(result), release_id))
    if 'error' in result:
        raise DatasetError(result['error'])
    return result


def delete(conn, root: Path, release_id):
    row = find(conn, release_id)
    if conn.execute(
            "SELECT 1 FROM base_model_jobs WHERE kind IN ('release','release-verify') AND status IN ('queued','running') "
            "AND request->>'releaseId' = %s", (str(release_id),)).fetchone():
        raise DatasetError('Wait for the release job to finish.')
    conn.execute('DELETE FROM releases WHERE id=%s', (release_id,))
    shutil.rmtree(storage_path(root, row['storage_key']), ignore_errors=True)
