import json
import os

import pytest
from fastapi.testclient import TestClient

from app.base_models import store
from app.datasets.storage import DatasetError, storage_path
from app.main import create_app

REVISION = 'a' * 40
LICENSE = {'id': 'apache-2.0', 'name': None, 'link': None, 'gated': False}


@pytest.fixture
def studio(test_database, tmp_path, monkeypatch):
    monkeypatch.setenv('STUDIO_DATA_DIR', str(tmp_path / 'data'))
    with TestClient(create_app(test_database, enable_worker=False)) as client:
        with client.app.state.pool.connection() as conn:
            conn.execute('DELETE FROM base_models')
        yield client


def model_dir(path, **config):
    path.mkdir(parents=True)
    (path / 'config.json').write_text(json.dumps({'model_type': 'qwen2', 'architectures': ['Qwen2ForCausalLM'],
                                                  'vocab_size': 32, 'hidden_size': 8, 'num_hidden_layers': 1, **config}))
    (path / 'tokenizer_config.json').write_text(json.dumps({'chat_template': '{{ messages }}'}))
    (path / 'tokenizer.json').write_text('{}')
    (path / 'model.safetensors').write_bytes(b'weights')
    return path


def imported(client, tmp_path, name='staging', repo='owner/model', revision=REVISION):
    staging = model_dir(tmp_path / name)
    manifest = store.build_manifest(staging, repo, revision, LICENSE)
    with client.app.state.pool.connection() as conn:
        return store.register(conn, client.app.state.data_root, staging, manifest, {'loaded': True, 'device': 'cpu'})


@pytest.mark.parametrize('repo,revision', [('owner/model', 'main'), ('owner/model', 'A' * 40), ('owner/model', 'a' * 39),
                                           ('../model', REVISION), ('model', REVISION), ('owner/model/x', REVISION)])
def test_imports_require_a_repository_and_full_commit(tmp_path, repo, revision):
    with pytest.raises(DatasetError):
        store.build_manifest(model_dir(tmp_path / 'm'), repo, revision, LICENSE)


@pytest.mark.parametrize('change,message', [
    (lambda p: (p / 'pytorch_model.bin').write_bytes(b'pickle'), 'Unexpected model file'),
    (lambda p: (p / 'modeling_custom.py').write_text('x'), 'Unexpected model file'),
    (lambda p: (p / 'nested').mkdir(), 'Unexpected folder'),
    (lambda p: (p / 'model.safetensors').unlink(), 'no safetensors'),
    (lambda p: (p / 'tokenizer.json').unlink(), 'tokenizer files'),
    (lambda p: (p / 'tokenizer_config.json').write_text('{}'), 'no chat template'),
    (lambda p: (p / 'config.json').write_text(json.dumps({'model_type': 'gpt_custom'})), 'not supported'),
    (lambda p: (p / 'config.json').write_text(json.dumps({'model_type': 'qwen2', 'auto_map': {'x': 'y'}})), 'remote code'),
    (lambda p: (p / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {'w': 'model-00001-of-00002.safetensors'}})), 'index'),
    (lambda p: os.symlink(p / 'tokenizer.json', p / 'vocab.json'), 'links'),
])
def test_manifest_rejects_unsafe_or_incomplete_models(tmp_path, change, message):
    path = model_dir(tmp_path / 'm')
    change(path)
    with pytest.raises(DatasetError, match=message):
        store.build_manifest(path, 'owner/model', REVISION, LICENSE)


def test_manifest_records_hashes_architecture_and_template(tmp_path):
    manifest = store.build_manifest(model_dir(tmp_path / 'm'), 'owner/model', REVISION, LICENSE)
    assert set(manifest['files']) == {'config.json', 'tokenizer_config.json', 'tokenizer.json', 'model.safetensors'}
    assert manifest['files']['model.safetensors']['sizeBytes'] == 7 and len(manifest['files']['model.safetensors']['sha256']) == 64
    assert manifest['architecture']['modelType'] == 'qwen2' and manifest['architecture']['vocabSize'] == 32
    assert len(manifest['chatTemplateSha256']) == 64 and manifest['license'] == LICENSE


def test_unconfirmed_license_blocks_use_until_confirmed(studio, tmp_path):
    row = imported(studio, tmp_path)
    with studio.app.state.pool.connection() as conn:
        with pytest.raises(DatasetError, match='Confirm the base model license'):
            store.verified_model(conn, studio.app.state.data_root, row['id'])
    listed = studio.get('/api/base-models').json()
    assert [m['licenseStatus'] for m in listed] == ['pending'] and listed[0]['repoId'] == 'owner/model'
    assert studio.post(f"/api/base-models/{row['id']}/license", json={'acknowledged': False, 'usage': 'personal-study'}).status_code == 422
    assert studio.post(f"/api/base-models/{row['id']}/license", json={'acknowledged': True, 'usage': 'resale'}).status_code == 422
    confirmed = studio.post(f"/api/base-models/{row['id']}/license", json={'acknowledged': True, 'usage': 'personal-study'})
    assert confirmed.status_code == 200 and confirmed.json()['licenseConfirmation']['usage'] == 'personal-study'
    assert confirmed.json()['licenseConfirmation']['license'] == 'apache-2.0'
    assert studio.post(f"/api/base-models/{row['id']}/license", json={'acknowledged': True, 'usage': 'personal-study'}).status_code == 409
    with studio.app.state.pool.connection() as conn:
        directory, _ = store.verified_model(conn, studio.app.state.data_root, row['id'])
    assert (directory / 'model.safetensors').read_bytes() == b'weights'


@pytest.mark.parametrize('tamper', [
    lambda d: (d / 'model.safetensors').write_bytes(b'weightz'),
    lambda d: (d / 'model.safetensors').write_bytes(b'weights!'),
    lambda d: (d / 'README.md').write_text('added'),
    lambda d: (d / 'tokenizer.json').unlink(),
])
def test_changed_added_or_missing_files_are_rejected(studio, tmp_path, tamper):
    row = imported(studio, tmp_path)
    assert studio.post(f"/api/base-models/{row['id']}/verify").json() == {'id': str(row['id']), 'filesVerified': 4}
    tamper(storage_path(studio.app.state.data_root, row['storage_key']))
    response = studio.post(f"/api/base-models/{row['id']}/verify")
    assert response.status_code == 409 and 're-import' in response.json()['detail']
    with studio.app.state.pool.connection() as conn:
        with pytest.raises(DatasetError):
            store.verified_model(conn, studio.app.state.data_root, row['id'], require_license=False)


def test_duplicate_revision_is_rejected_and_staging_kept_for_cleanup(studio, tmp_path):
    imported(studio, tmp_path)
    with pytest.raises(DatasetError, match='already imported'):
        imported(studio, tmp_path, name='second')
    assert (tmp_path / 'second' / 'model.safetensors').exists()
    other = imported(studio, tmp_path, name='third', revision='b' * 40)
    assert other['revision'] == 'b' * 40 and len(studio.get('/api/base-models').json()) == 2


def test_failed_load_check_is_never_registered(studio, tmp_path):
    staging = model_dir(tmp_path / 'm')
    manifest = store.build_manifest(staging, 'owner/model', REVISION, LICENSE)
    with studio.app.state.pool.connection() as conn:
        with pytest.raises(DatasetError, match='offline load check'):
            store.register(conn, studio.app.state.data_root, staging, manifest, {'loaded': False})
    assert studio.get('/api/base-models').json() == [] and staging.exists()


def test_delete_removes_row_and_files(studio, tmp_path):
    row = imported(studio, tmp_path)
    directory = storage_path(studio.app.state.data_root, row['storage_key'])
    assert studio.get(f"/api/base-models/{row['id']}").json()['fileCount'] == 4
    assert studio.delete(f"/api/base-models/{row['id']}").status_code == 204
    assert not directory.exists()
    assert studio.get(f"/api/base-models/{row['id']}").status_code == 404
    assert studio.delete(f"/api/base-models/{row['id']}").status_code == 404
    assert studio.get('/api/base-models/not-a-uuid').status_code == 422
