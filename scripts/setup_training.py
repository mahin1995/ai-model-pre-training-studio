#!/usr/bin/env python3
"""Explicit, isolated training setup. Never changes the API environment."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('cpu', 'cu128'), default='cpu')
    parser.add_argument('--python', help='Optional compatible Python interpreter')
    parser.add_argument('--wheelhouse', help='Optional directory containing previously downloaded wheels')
    parser.add_argument('--offline', action='store_true', help='Install only from --wheelhouse and local pip cache')
    parser.add_argument('--environment', default='.venv-training',
                        help='Environment directory, relative to the repository root. Use a separate one, such as '
                             '.venv-training-cu128, to keep checkpoints from the existing runtime loadable.')
    parser.add_argument('--finetune', action='store_true',
                        help='Also install the pinned LoRA fine-tuning packages (requirements-finetune.txt)')
    args = parser.parse_args()
    if args.offline and not args.wheelhouse:
        parser.error('--offline requires --wheelhouse')
    environment = (ROOT / args.environment).resolve()
    if not environment.is_relative_to(ROOT) or not environment.name.startswith('.venv-training'):
        parser.error('--environment must be a .venv-training* directory inside the repository.')
    python = environment / 'bin/python'
    if not python.exists():
        candidates = [args.python] if args.python else [shutil.which(name) for name in ('python3.13', 'python3.12')]
        if not args.python:
            candidates.append(sys.executable)
        interpreter = next((candidate for candidate in candidates if candidate and subprocess.run(
            [candidate, '-m', 'ensurepip', '--version'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ).returncode == 0), None)
        if interpreter is None:
            parser.error('No selected Python interpreter has ensurepip. Install its venv package or pass --python.')
        subprocess.run([interpreter, '-m', 'venv', str(environment)], check=True)
    pip = [str(python), '-m', 'pip']
    cache = ['--find-links', args.wheelhouse] if args.wheelhouse else []
    # Resolve the entire wheel set before installing. Python/CUDA combinations
    # without binary support fail without changing the working API environment.
    torch_args = [f'torch==2.11.0+{args.profile}', '--index-url', f'https://download.pytorch.org/whl/{args.profile}'] + cache
    if args.wheelhouse:
        tag = subprocess.check_output([str(python), '-c', 'import sys;print(f"cp{sys.version_info.major}{sys.version_info.minor}")'], text=True).strip()
        wheels = sorted(Path(args.wheelhouse).glob(f'torch-2.11.0+{args.profile}-{tag}-{tag}-*.whl'))
        if wheels:
            torch_args[0] = str(wheels[0].resolve())
    requirements = ['-r', str(ROOT / 'backend/requirements-training.txt')] + cache
    if args.finetune:
        requirements[2:2] = ['-r', str(ROOT / 'backend/requirements-finetune.txt')]
    if args.offline:
        torch_args += ['--no-index']
        requirements += ['--no-index']
    for spec in (torch_args, requirements):
        subprocess.run(pip + ['install', '--dry-run', '--only-binary=:all:'] + spec, check=True)
    for spec in (torch_args, requirements):
        subprocess.run(pip + ['install', '--only-binary=:all:'] + spec, check=True)
    subprocess.run(pip + ['check'], check=True)
    installed = json.loads(subprocess.check_output(pip + ['list', '--format=json'], text=True))
    lock = ''.join(f"{package['name']}=={package['version']}\n" for package in installed if package['name'] != 'pip')
    (environment / 'installed-requirements.txt').write_text(lock)
    (environment / 'studio-runtime.json').write_text(json.dumps({'profile': args.profile, 'torch': '2.11.0', 'finetune': args.finetune}))
    print('Training environment ready. Run training-runtime checks in the Studio.')
    if environment != ROOT / '.venv-training':
        print(f'Select it by setting STUDIO_TRAINING_PYTHON={environment / "bin/python"} in .env and restarting the API.')


if __name__ == '__main__':
    try:
        main()
    except (OSError, subprocess.CalledProcessError):
        print('Training setup failed. Select a supported Python and CPU/CUDA wheel profile, then retry. The API environment is unchanged.', file=sys.stderr)
        sys.exit(1)
