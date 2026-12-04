#!/usr/bin/env python3
"""Zero-shot bake-off of imported base models on a frozen prompt set (Step 15 Phase C).

The Fine-tuning page does the same thing without a terminal (Bake-off → Run).
From a terminal, run with the API environment:

    .venv/bin/python scripts/bakeoff.py aviation-dev-v1.json

The prompt set is a file name in <data>/prompt-sets/. Every model must have a
confirmed license and pass a full file re-hash before it is loaded. Results are
written under <data>/assessments/bakeoff/<run>/ and stay out of version control.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))

from app.base_models import bakeoff  # noqa: E402
from app.config import data_root, database_url  # noqa: E402
from app.database import make_pool  # noqa: E402
from app.datasets.storage import DatasetError  # noqa: E402
from app.training.runtime import finetune_python  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('prompt_set', help='File name in <data>/prompt-sets/')
    parser.add_argument('--model', action='append', help='Base model ID or repository ID (default: all confirmed models)')
    parser.add_argument('--max-new-tokens', type=int, default=384)
    parser.add_argument('--training-python', type=Path, help='Interpreter (default: the fine-tuning runtime)')
    parser.add_argument('--run', help='Run ID (e.g. 20261204T120000Z) to add models to; models already in it are skipped')
    args = parser.parse_args()
    python = (args.training_python or finetune_python()).absolute()
    pool = make_pool(database_url())
    pool.open(wait=True, timeout=12)
    try:
        with pool.connection() as conn:
            rows = conn.execute("SELECT id, repo_id FROM base_models WHERE license_status='confirmed' ORDER BY created_at").fetchall()
            if args.model:
                rows = [r for r in rows if str(r['id']) in args.model or r['repo_id'] in args.model]
            last = {}

            def report(stage, **progress):
                key = (stage, progress.get('model'), progress.get('itemsDone', 0) // 10)
                if key != last.get('key'):
                    print(f"  {progress.get('model', '')} {stage} {progress.get('itemsDone', '')}", flush=True)
                    last['key'] = key
            result = bakeoff.run_bakeoff(conn, data_root(), Path(args.prompt_set).name, [str(r['id']) for r in rows],
                                         args.max_new_tokens, python, report, run_id=args.run)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    finally:
        pool.close()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except DatasetError as exc:
        print(f'Bake-off failed: {exc}', file=sys.stderr)
        sys.exit(1)
