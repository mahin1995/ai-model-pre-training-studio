"""Pinned pretrained base models: file manifests, registration and verified access.

The API process never imports Torch; loading is checked by ``verify_process`` in
the isolated training runtime. Base models are workspace-level, not per project,
because each one is several GiB and this is a single-user local workspace.
"""
import hashlib
import json
import re
import shutil
from pathlib import Path
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from ..datasets.storage import DatasetError, checksum, storage_path

REVISION = re.compile(r'^[0-9a-f]{40}$')
REPO = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$')
# Only weights in safetensors format and plain tokenizer/config files. No pickle
# weights and no remote code: loading never sets trust_remote_code.
ALLOWED = re.compile(r'^(config\.json|generation_config\.json|tokenizer\.json|tokenizer_config\.json'
                     r'|special_tokens_map\.json|vocab\.json|merges\.txt|added_tokens\.json|tokenizer\.model'
                     r'|chat_template\.jinja|chat_template\.json|model\.safetensors|model-\d{5}-of-\d{5}\.safetensors'
                     r'|model\.safetensors\.index\.json|LICENSE(\.txt|\.md)?|README\.md)$')
DOWNLOAD_PATTERNS = ['*.json', '*.safetensors', '*.txt', '*.model', '*.jinja', 'LICENSE*', 'README.md']
# Architectures loadable by the pinned Transformers 4.57.6 without remote code.
SUPPORTED_TYPES = {'qwen2', 'qwen3', 'llama', 'mistral', 'gemma2', 'gemma3_text', 'phi3'}
MAX_BYTES = 24 * 1024**3


def check_reference(repo_id: str, revision: str):
    if not REPO.fullmatch(repo_id or ''):
        raise DatasetError('Use a Hugging Face repository ID such as owner/model.')
    if not REVISION.fullmatch(revision or ''):
        raise DatasetError('Pin the import to a full 40-character commit hash, not a branch or tag.')


def read_template(directory: Path) -> str:
    if (directory / 'chat_template.jinja').is_file():
        return (directory / 'chat_template.jinja').read_text(encoding='utf-8')
    if (directory / 'chat_template.json').is_file():
        return json.loads((directory / 'chat_template.json').read_text(encoding='utf-8')).get('chat_template') or ''
    config = json.loads((directory / 'tokenizer_config.json').read_text(encoding='utf-8'))
    template = config.get('chat_template') or ''
    return template if isinstance(template, str) else json.dumps(template, sort_keys=True)


def build_manifest(directory: Path, repo_id: str, revision: str, license_info: dict) -> dict:
    """Describe a downloaded model directory, rejecting anything unexpected."""
    check_reference(repo_id, revision)
    files = {}
    for path in sorted(directory.rglob('*')):
        relative = path.relative_to(directory).as_posix()
        if path.is_symlink():
            raise DatasetError(f'Model files must not be links: {relative}')
        if path.is_dir():
            raise DatasetError(f'Unexpected folder in model files: {relative}')
        if not ALLOWED.fullmatch(relative):
            raise DatasetError(f'Unexpected model file: {relative}. Only safetensors weights and tokenizer/config files are accepted.')
        files[relative] = {'sizeBytes': path.stat().st_size, 'sha256': checksum(path)}
    for required in ('config.json', 'tokenizer_config.json'):
        if required not in files:
            raise DatasetError(f'The model is missing {required}.')
    if 'tokenizer.json' not in files and 'tokenizer.model' not in files:
        raise DatasetError('The model is missing its tokenizer files.')
    shards = sorted(name for name in files if name.endswith('.safetensors'))
    if not shards:
        raise DatasetError('The model has no safetensors weights.')
    if 'model.safetensors.index.json' in files:
        index = json.loads((directory / 'model.safetensors.index.json').read_text(encoding='utf-8'))
        if sorted(set(index.get('weight_map', {}).values())) != shards:
            raise DatasetError('The weight index does not match the downloaded shards.')
    total = sum(entry['sizeBytes'] for entry in files.values())
    if total > MAX_BYTES:
        raise DatasetError('The model exceeds the 24 GiB base-model limit.')
    config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    text_config = config.get('text_config') or config
    if config.get('model_type') not in SUPPORTED_TYPES:
        raise DatasetError(f"Architecture {config.get('model_type')!r} is not supported by the pinned runtime.")
    if config.get('auto_map'):
        raise DatasetError('Models that require remote code are not supported.')
    template = read_template(directory)
    if not template.strip():
        raise DatasetError('The model has no chat template. Import an instruction-tuned model.')
    return {
        'schemaVersion': 1, 'repoId': repo_id, 'revision': revision, 'files': files, 'totalBytes': total,
        'chatTemplateSha256': hashlib.sha256(template.encode('utf-8')).hexdigest(),
        'license': license_info,
        'architecture': {
            'modelType': config.get('model_type'), 'architectures': config.get('architectures', []),
            'vocabSize': text_config.get('vocab_size'), 'hiddenSize': text_config.get('hidden_size'),
            'layers': text_config.get('num_hidden_layers'), 'attentionHeads': text_config.get('num_attention_heads'),
            'keyValueHeads': text_config.get('num_key_value_heads'),
            'maxPositionEmbeddings': text_config.get('max_position_embeddings'),
            'dtype': config.get('torch_dtype') or config.get('dtype'),
            'tieWordEmbeddings': config.get('tie_word_embeddings'),
        },
    }


def base_key(model_id: UUID) -> str:
    return f'base-models/{model_id}'


def register(conn, root: Path, staging: Path, manifest: dict, verification: dict) -> dict:
    """Publish a verified staging directory and its metadata as one step."""
    if not verification.get('loaded'):
        raise DatasetError('The model did not pass the offline load check.')
    model_id = uuid4()
    final = storage_path(root, base_key(model_id))
    with conn.transaction():
        if conn.execute('SELECT 1 FROM base_models WHERE repo_id=%s AND revision=%s',
                        (manifest['repoId'], manifest['revision'])).fetchone():
            raise DatasetError('This model revision is already imported.')
        final.parent.mkdir(parents=True, exist_ok=True)
        staging.rename(final)
        try:
            row = conn.execute('''INSERT INTO base_models(id, repo_id, revision, storage_key, manifest, verification)
                VALUES(%s,%s,%s,%s,%s,%s) RETURNING *''', (model_id, manifest['repoId'], manifest['revision'],
                base_key(model_id), Jsonb(manifest), Jsonb(verification))).fetchone()
        except Exception:
            final.rename(staging)
            raise
    return row


def find(conn, model_id, lock=False):
    row = conn.execute('SELECT * FROM base_models WHERE id=%s' + (' FOR UPDATE' if lock else ''), (model_id,)).fetchone()
    if not row:
        raise DatasetError('Base model not found.')
    return row


def verify_files(root: Path, row) -> Path:
    """Re-hash every file and reject missing, changed or extra files."""
    directory = storage_path(root, row['storage_key'])
    expected = row['manifest']['files']
    try:
        present = {p.relative_to(directory).as_posix() for p in directory.rglob('*')}
        if present != set(expected):
            raise DatasetError('Base model files were added or removed after import. Delete and re-import it.')
        for name, entry in expected.items():
            path = (directory / name).resolve()
            if (not path.is_relative_to(directory.resolve()) or path.stat().st_size != entry['sizeBytes']
                    or checksum(path) != entry['sha256']):
                raise DatasetError('Base model files changed after import. Delete and re-import it.')
    except OSError:
        raise DatasetError('Base model files are unavailable. Check the data directory or re-import it.') from None
    return directory


def verified_model(conn, root: Path, model_id, require_license=True):
    """Return (directory, row) for a base model that is safe to load."""
    row = find(conn, model_id)
    if require_license and row['license_status'] != 'confirmed':
        raise DatasetError('Confirm the base model license before using it.')
    return verify_files(root, row), row


def delete(conn, root: Path, model_id):
    with conn.transaction():
        row = find(conn, model_id, lock=True)
        if conn.execute('SELECT 1 FROM finetune_runs WHERE base_model_id=%s LIMIT 1', (model_id,)).fetchone():
            raise DatasetError('Fine-tuning runs use this base model. Delete those runs first.')
        conn.execute('DELETE FROM base_models WHERE id=%s', (model_id,))
    shutil.rmtree(storage_path(root, row['storage_key']), ignore_errors=True)


def public(row) -> dict:
    manifest = row['manifest']
    return {'id': str(row['id']), 'repoId': row['repo_id'], 'revision': row['revision'],
            'architecture': manifest['architecture'], 'totalBytes': manifest['totalBytes'],
            'fileCount': len(manifest['files']), 'chatTemplateSha256': manifest['chatTemplateSha256'],
            'license': manifest['license'], 'licenseStatus': row['license_status'],
            'licenseConfirmation': row['license_confirmation'], 'verification': row['verification'],
            'createdAt': row['created_at'].isoformat()}
