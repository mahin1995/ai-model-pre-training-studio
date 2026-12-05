#!/usr/bin/env python3
"""Import a pinned pretrained base model into the Studio (Step 15 Phase B).

The Fine-tuning page does the same thing without a terminal (Base models →
Import). From a terminal, run with the API environment:

    .venv/bin/python scripts/import_base_model.py Qwen/Qwen3-1.7B --latest
    .venv/bin/python scripts/import_base_model.py Qwen/Qwen3-1.7B --revision <40-character commit>

--latest only prints the current commit so you can pin it; it changes nothing.
Downloads resume after an interruption, and each file must match the hash Hugging
Face publishes for it. The model must pass an offline load check in the
fine-tuning runtime before it is registered. Confirm its license in the Studio
before using it. Do not run this while the UI imports the same model.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

from app.base_models import importer  # noqa: E402
from app.config import data_root, database_url  # noqa: E402
from app.database import make_pool, migrate  # noqa: E402
from app.datasets.storage import DatasetError  # noqa: E402
from app.training.runtime import finetune_python  # noqa: E402


def printer():
    state = {'tick': 0.0, 'stage': None, 'mark': None}

    def report(stage, **progress):
        now = time.monotonic()
        if stage == state['stage'] and now - state['tick'] < 30:
            return
        line = f'  {stage}'
        if 'doneBytes' in progress:
            rate = ''
            if state['mark'] and stage == 'downloading':
                rate = f" at {(progress['doneBytes'] - state['mark'][1]) / (now - state['mark'][0]) / 1024**2:.2f} MiB/s"
            line += f" {progress.get('file', '')}: {progress['doneBytes'] / 1024**2:,.0f}/{progress['totalBytes'] / 1024**2:,.0f} MiB{rate}"
            state['mark'] = (now, progress['doneBytes'])
        if progress.get('note'):
            line += f" ({progress['note']})"
        print(line, flush=True)
        state.update(tick=now, stage=stage)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('repo_id')
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument('--revision', help='Full 40-character commit hash to import')
    target.add_argument('--latest', action='store_true', help='Print the current commit hash and license, then exit')
    parser.add_argument('--training-python', type=Path, help='Interpreter for the load check '
                        '(default: STUDIO_FINETUNE_PYTHON, .venv-training-cu128, then the training runtime)')
    parser.add_argument('--from-directory', type=Path, help='Use files already downloaded elsewhere. They are checked '
                        'against the upstream hashes; missing files are downloaded.')
    args = parser.parse_args()
    if args.latest:
        print(json.dumps(importer.lookup(args.repo_id), indent=2, ensure_ascii=False))
        return 0
    python = (args.training_python or finetune_python()).absolute()
    pool = make_pool(database_url())
    try:
        pool.open(wait=True, timeout=12)
        migrate(pool)
        with pool.connection() as conn:
            print(f'Importing {args.repo_id}@{args.revision[:12]} (resumable) ...', flush=True)
            row = importer.run_import(conn, data_root(), args.repo_id, args.revision, python, printer(),
                                      source=args.from_directory)
        print(json.dumps({'id': str(row['id']), 'repoId': row['repo_id'], 'revision': row['revision'],
                          'licenseStatus': row['license_status'], 'verification': row['verification']},
                         indent=2, ensure_ascii=False))
        print('Imported. Confirm the license in the Studio before using this model.')
        return 0
    finally:
        pool.close()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except DatasetError as exc:
        print(f'Import failed: {exc}', file=sys.stderr)
        sys.exit(1)
