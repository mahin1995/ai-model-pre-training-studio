"""Look up and import pinned base models from Hugging Face (Step 15 Phase B).

Used by the import worker (UI) and scripts/import_base_model.py (terminal).
Files download over HTTPS with byte-range resume into a fixed folder per
repository and commit, and each file must match the hash Hugging Face publishes
for it (SHA-256 for LFS files, git blob SHA-1 otherwise) before it is accepted.
"""
import fcntl
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from ..datasets.storage import DatasetError
from ..training.runtime import BACKEND, child_environment
from . import store


class Cancelled(Exception):
    pass


def hf_token() -> str | None:
    """Optional read token from HF_TOKEN in .env. Sent only to huggingface.co; never stored or logged."""
    return (os.getenv('HF_TOKEN') or '').strip() or None


def _api():
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
    from huggingface_hub import HfApi
    return HfApi(token=hf_token() or False)  # False: never fall back to a token cached elsewhere on this machine.


NEEDS_TOKEN = ('This model is gated. Add a Hugging Face read token as HF_TOKEN in the .env file, restart the server, '
               'and accept the license on the model page.')


def needs_approval(repo_id: str) -> str:
    return (f'Your Hugging Face account has no access to this gated model yet. Open https://huggingface.co/{repo_id} '
            'while signed in, accept the license, wait for approval, then look it up again.')


def access_problem(repo_id: str, info) -> str | None:
    """None if the files can be downloaded; otherwise what the user must do first."""
    if not info.gated:
        return None
    if not hf_token():
        return NEEDS_TOKEN
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
    try:
        _api().auth_check(repo_id)
    except (GatedRepoError, RepositoryNotFoundError):
        return needs_approval(repo_id)
    except (HfHubHTTPError, OSError) as exc:
        if getattr(getattr(exc, 'response', None), 'status_code', None) == 401:
            return 'Hugging Face rejected HF_TOKEN. Create a new read token and update .env.'
        return f'Could not check access on Hugging Face ({type(exc).__name__}). Retry.'
    return None


def account() -> dict:
    """Whether a token is configured and which account it belongs to (name only)."""
    if not hf_token():
        return {'tokenConfigured': False, 'user': None}
    try:
        return {'tokenConfigured': True, 'user': _api().whoami().get('name')}
    except Exception as exc:  # noqa: BLE001 - the token value must never reach a message.
        status = getattr(getattr(exc, 'response', None), 'status_code', None)
        return {'tokenConfigured': True, 'user': None,
                'error': 'Hugging Face rejected HF_TOKEN. Create a new read token and update .env.' if status == 401
                else 'Could not reach Hugging Face to check the token.'}


SORTS = {'downloads': 'downloads', 'likes': 'likes', 'trending': 'trending_score', 'recent': 'last_modified'}


def search(query: str, max_parameters: str | None, sort: str, bangla: bool, limit: int) -> list[dict]:
    """Text-generation models on Hugging Face, with what an import would need to know."""
    from huggingface_hub.utils import HfHubHTTPError
    options = {'pipeline_tag': 'text-generation', 'sort': SORTS[sort], 'limit': limit,
               'expand': ['safetensors', 'gated', 'downloads', 'likes', 'cardData', 'config', 'lastModified']}
    if query:
        options['search'] = query
    if max_parameters:
        options['num_parameters'] = f'max:{max_parameters}'
    if bangla:
        options['filter'] = 'bn'
    try:
        models = list(_api().list_models(**options))
    except (HfHubHTTPError, OSError) as exc:
        raise DatasetError(f'Could not reach Hugging Face ({type(exc).__name__}). Check the internet connection and retry.') from None
    found = []
    for m in models:
        card = m.card_data.to_dict() if m.card_data else {}
        model_type = (m.config or {}).get('model_type')
        parameters = m.safetensors.total if m.safetensors else None
        problems = []
        if model_type not in store.SUPPORTED_TYPES:
            problems.append(f'Architecture {model_type!r} is not supported.' if model_type else 'Unknown architecture.')
        if parameters is None:
            problems.append('No safetensors weights.')
        found.append({'repoId': m.id, 'downloads': m.downloads, 'likes': m.likes, 'gated': bool(m.gated),
                      'parameters': parameters, 'license': card.get('license'), 'modelType': model_type,
                      'lastModified': m.last_modified.isoformat() if m.last_modified else None,
                      'supported': not problems, 'problems': problems})
    return found


def license_of(info) -> dict:
    card = info.card_data.to_dict() if info.card_data else {}
    return {'id': card.get('license') or 'unknown', 'name': card.get('license_name'),
            'link': card.get('license_link'), 'gated': bool(info.gated)}


def wanted_files(info):
    return [s for s in info.siblings if '/' not in s.rfilename
            and any(fnmatch.fnmatch(s.rfilename, pattern) for pattern in store.DOWNLOAD_PATTERNS)]


def file_size(sibling) -> int:
    return sibling.lfs.size if sibling.lfs else sibling.size


def model_info(repo_id: str, revision: str | None = None):
    from huggingface_hub.utils import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError, RevisionNotFoundError
    if not store.REPO.fullmatch(repo_id or ''):
        raise DatasetError('Use a Hugging Face repository ID such as owner/model.')
    try:
        return _api().model_info(repo_id, revision=revision, files_metadata=True)
    except RevisionNotFoundError:
        raise DatasetError('That commit does not exist in the repository.') from None
    except GatedRepoError:
        raise DatasetError(needs_approval(repo_id) if hf_token() else NEEDS_TOKEN) from None
    except RepositoryNotFoundError:
        raise DatasetError('No public model with that ID was found on Hugging Face.') from None
    except (HfHubHTTPError, OSError) as exc:
        raise DatasetError(f'Could not reach Hugging Face ({type(exc).__name__}). Check the internet connection and retry.') from None


def lookup(repo_id: str) -> dict:
    """Describe the current commit of a repository without downloading weights."""
    info = model_info(repo_id)
    files = wanted_files(info)
    config = info.config or {}
    problems = []
    access = access_problem(repo_id, info)
    if access:
        problems.append(access)
    if config.get('model_type') not in store.SUPPORTED_TYPES:
        problems.append(f"Architecture {config.get('model_type')!r} is not supported by the pinned runtime.")
    if not any(f.rfilename.endswith('.safetensors') for f in files):
        problems.append('No safetensors weights.')
    if not any(f.rfilename == 'tokenizer_config.json' for f in files):
        problems.append('No tokenizer configuration.')
    parameters = getattr(info.safetensors, 'total', None) if info.safetensors else None
    return {'repoId': repo_id, 'revision': info.sha, 'license': license_of(info), 'modelType': config.get('model_type'),
            'parameters': parameters, 'downloadBytes': sum(file_size(f) for f in files), 'files': len(files),
            'lastModified': info.last_modified.isoformat() if info.last_modified else None,
            'access': 'public' if not info.gated else 'granted' if not access else 'needs-token' if 'HF_TOKEN' in access else 'needs-approval',
            'supported': not problems, 'problems': problems}


def staging_folder(root: Path, repo_id: str, revision: str) -> Path:
    key = hashlib.sha256(f'{repo_id}@{revision}'.encode()).hexdigest()[:16]
    return root / 'base-models' / f'.download-{key}'


def upstream_matches(path: Path, sibling) -> bool:
    if sibling.lfs:
        digest, expected = hashlib.sha256(), sibling.lfs.sha256
    else:
        digest, expected = hashlib.sha1(), sibling.blob_id
        digest.update(f'blob {path.stat().st_size}\0'.encode())
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest() == expected


def fetch(url: str, part: Path, size: int, on_bytes):
    """Download into `part`, continuing from its current length. on_bytes(n) may raise Cancelled."""
    import httpx
    start = part.stat().st_size if part.exists() else 0
    if start > size:
        part.unlink()
        start = 0
    if start == size:
        return
    headers = {'Range': f'bytes={start}-'} if start else {}
    if (token := hf_token()) and url.startswith('https://huggingface.co/'):
        # httpx drops Authorization when a redirect leaves huggingface.co, so the CDN never sees the token.
        headers['Authorization'] = f'Bearer {token}'

    with httpx.stream('GET', url, headers=headers, follow_redirects=True, timeout=httpx.Timeout(30, read=90)) as response:
        if response.status_code == 200 and start:
            start = 0  # Server ignored the range: restart this file.
            on_bytes(-part.stat().st_size)
        elif response.status_code not in (200, 206):
            response.raise_for_status()
        with part.open('ab' if start else 'wb') as stream:
            for chunk in response.iter_bytes(1 << 20):
                stream.write(chunk)
                on_bytes(len(chunk))


def download(info, repo_id: str, revision: str, staging: Path, report, attempts=30, source: Path | None = None,
             fetcher=fetch, wait=time.sleep):
    """Fetch every wanted file into `staging`. report(stage, **progress) may raise Cancelled."""
    staging.mkdir(parents=True, exist_ok=True)
    files = wanted_files(info)
    total = sum(file_size(f) for f in files)

    def present(sibling):
        target, part = staging / sibling.rfilename, staging / f'{sibling.rfilename}.part'
        return target.stat().st_size if target.exists() else part.stat().st_size if part.exists() else 0

    done = sum(present(f) for f in files)
    report('downloading', doneBytes=done, totalBytes=total)
    for sibling in files:
        name, size = sibling.rfilename, file_size(sibling)
        target, part = staging / name, staging / f'{name}.part'
        if target.exists() and target.stat().st_size == size:
            continue  # Verified against upstream before it was renamed into place.
        if source and (source / name).is_file() and (source / name).stat().st_size == size:
            done -= present(sibling)
            shutil.copyfile(source / name, part)
            done += size
        url = f'https://huggingface.co/{repo_id}/resolve/{revision}/{name}'

        def on_bytes(count, name=name):
            nonlocal done
            done += count
            report('downloading', file=name, doneBytes=done, totalBytes=total)

        for attempt in range(1, attempts + 1):
            try:
                fetcher(url, part, size, on_bytes)
                break
            except Cancelled:
                raise
            except Exception as exc:
                if attempt == attempts:
                    raise DatasetError(f'Downloading {name} kept failing ({type(exc).__name__}). Retry to resume.') from None
                done = sum(present(f) for f in files)
                pause = min(60, 5 * attempt)
                report('waiting', file=name, doneBytes=done, totalBytes=total,
                       note=f'{type(exc).__name__}; resuming in {pause} s (attempt {attempt + 1})')
                for _ in range(pause):
                    wait(1)
                    report('waiting', file=name, doneBytes=done, totalBytes=total)
        report('verifying', file=name, doneBytes=done, totalBytes=total)
        if part.stat().st_size != size or not upstream_matches(part, sibling):
            done -= part.stat().st_size
            part.unlink()
            raise DatasetError(f'{name} does not match the hash published by Hugging Face. Retry to download it again.')
        part.rename(target)


def offline_check(python: Path, directory: Path, heartbeat=lambda: None) -> dict:
    """Load the model offline in the training runtime. heartbeat() may raise to stop the check."""
    from ..tokenizers.jobs import stop_child
    if not python.is_file():
        raise DatasetError('The fine-tuning runtime is not installed. Run scripts/setup_training.py '
                           '--profile cu128 --environment .venv-training-cu128 --finetune once.')
    process = subprocess.Popen([str(python), '-m', 'app.base_models.verify_process', str(directory)], cwd=BACKEND,
                               env=child_environment(), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                               start_new_session=os.name == 'posix')
    deadline = time.monotonic() + 1800
    try:
        while True:
            try:
                output, _ = process.communicate(timeout=1)
                break
            except subprocess.TimeoutExpired:
                pass
            if time.monotonic() > deadline:
                raise DatasetError('The offline load check took longer than 30 minutes.')
            heartbeat()
    finally:
        if process.poll() is None:
            stop_child(process)
    lines = output.strip().splitlines()
    try:
        result = json.loads(lines[-1])
    except (IndexError, ValueError):
        result = {'loaded': False, 'error': 'The load check produced no result.'}
    if process.returncode is None or process.returncode or not result.get('loaded'):
        raise DatasetError('Offline load check failed: ' + str(result.get('error', 'unknown error')))
    return result


def run_import(conn, root: Path, repo_id: str, revision: str, python: Path, report, source: Path | None = None,
               info=None, checker=offline_check, **download_options) -> dict:
    """Download, verify, load-check and register one pinned model. Returns the base_models row."""
    store.check_reference(repo_id, revision)
    if conn.execute('SELECT 1 FROM base_models WHERE repo_id=%s AND revision=%s', (repo_id, revision)).fetchone():
        raise DatasetError('This model revision is already imported.')
    info = info or model_info(repo_id, revision)
    if info.sha != revision:
        raise DatasetError('Hugging Face resolved a different commit than requested.')
    if problem := access_problem(repo_id, info):
        raise DatasetError(problem)
    staging = staging_folder(root, repo_id, revision)
    staging.mkdir(parents=True, exist_ok=True)
    lock = (staging.parent / f'{staging.name}.lock').open('w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise DatasetError('Another process is already downloading this model. Wait for it to finish.') from None
    try:
        return _finish_import(conn, root, info, repo_id, revision, staging, python, report, source, checker, download_options)
    finally:
        lock.close()


def _finish_import(conn, root, info, repo_id, revision, staging, python, report, source, checker, download_options):
    download(info, repo_id, revision, staging, report, source=source, **download_options)
    try:
        report('hashing')
        manifest = store.build_manifest(staging, repo_id, revision, license_of(info))
        report('load-check', totalBytes=manifest['totalBytes'])
        verification = checker(python, staging, lambda: report('load-check', totalBytes=manifest['totalBytes']))
        report('registering')
        return store.register(conn, root, staging, manifest, verification)
    except DatasetError:
        shutil.rmtree(staging, ignore_errors=True)  # Invalid files: never resume from them.
        raise
