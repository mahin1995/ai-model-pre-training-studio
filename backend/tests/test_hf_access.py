"""Hugging Face token, gated-model access and model search (Step 15 Phase B). No network."""
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.base_models import importer
from app.datasets.storage import DatasetError
from app.main import create_app

TOKEN = 'hf_secretvalue123'


class FakeApi:
    def __init__(self, access=None, whoami=None, models=()):
        self.access, self._whoami, self.models, self.calls = access, whoami, models, []

    def auth_check(self, repo_id):
        if self.access:
            raise self.access

    def whoami(self):
        if isinstance(self._whoami, Exception):
            raise self._whoami
        return {'name': self._whoami, 'auth': {'accessToken': {'role': 'read'}}}

    def list_models(self, **options):
        self.calls.append(options)
        return iter(self.models)


def gated_error():
    from huggingface_hub.utils import GatedRepoError
    return GatedRepoError('no access', response=SimpleNamespace(status_code=403, headers={}, request=None))


@pytest.fixture
def api(monkeypatch):
    fake = FakeApi()
    monkeypatch.setattr(importer, '_api', lambda: fake)
    return fake


def test_gated_models_need_a_token_and_approved_access(monkeypatch, api):
    gated, public = SimpleNamespace(gated='manual'), SimpleNamespace(gated=False)
    monkeypatch.delenv('HF_TOKEN', raising=False)
    assert importer.access_problem('google/gemma-3-1b-it', public) is None
    assert 'HF_TOKEN' in importer.access_problem('google/gemma-3-1b-it', gated)
    monkeypatch.setenv('HF_TOKEN', TOKEN)
    api.access = gated_error()
    problem = importer.access_problem('google/gemma-3-1b-it', gated)
    assert 'accept the license' in problem and 'huggingface.co/google/gemma-3-1b-it' in problem
    api.access = None
    assert importer.access_problem('google/gemma-3-1b-it', gated) is None


def test_imports_of_gated_models_without_access_are_refused(monkeypatch, api):
    monkeypatch.delenv('HF_TOKEN', raising=False)
    info = SimpleNamespace(sha='a' * 40, gated='auto')
    conn = SimpleNamespace(execute=lambda *a: SimpleNamespace(fetchone=lambda: None))
    with pytest.raises(DatasetError, match='HF_TOKEN'):
        importer.run_import(conn, None, 'meta-llama/Llama-3.2-1B-Instruct', 'a' * 40, None, None, info=info)


@contextmanager
def captured(seen):
    yield SimpleNamespace(status_code=200, iter_bytes=lambda size: iter([b'abc']), raise_for_status=lambda: None)


def test_the_token_is_sent_only_to_hugging_face(monkeypatch, tmp_path):
    import httpx
    seen = []
    monkeypatch.setattr(httpx, 'stream', lambda method, url, headers, **k: (seen.append((url, dict(headers))), captured(seen))[1])
    monkeypatch.delenv('HF_TOKEN', raising=False)
    importer.fetch('https://huggingface.co/o/m/resolve/x/config.json', tmp_path / 'a.part', 3, lambda n: None)
    assert 'Authorization' not in seen[-1][1]
    monkeypatch.setenv('HF_TOKEN', TOKEN)
    importer.fetch('https://huggingface.co/o/m/resolve/x/config.json', tmp_path / 'b.part', 3, lambda n: None)
    assert seen[-1][1]['Authorization'] == f'Bearer {TOKEN}'
    importer.fetch('https://example.org/config.json', tmp_path / 'c.part', 3, lambda n: None)
    assert 'Authorization' not in seen[-1][1]


def test_account_status_never_returns_the_token(monkeypatch, api):
    monkeypatch.delenv('HF_TOKEN', raising=False)
    assert importer.account() == {'tokenConfigured': False, 'user': None}
    monkeypatch.setenv('HF_TOKEN', TOKEN)
    api._whoami = 'mahin'
    assert importer.account() == {'tokenConfigured': True, 'user': 'mahin'}
    from huggingface_hub.utils import HfHubHTTPError
    api._whoami = HfHubHTTPError(f'401 for token {TOKEN}', response=SimpleNamespace(status_code=401, headers={}, request=None))
    result = importer.account()
    assert 'rejected HF_TOKEN' in result['error'] and TOKEN not in str(result)


def test_search_maps_models_and_flags_unsupported_ones(api):
    config = lambda t: {'model_type': t}  # noqa: E731
    api.models = [
        SimpleNamespace(id='Qwen/Qwen3-1.7B', downloads=10, likes=2, gated=False, safetensors=SimpleNamespace(total=2_000_000_000),
                        card_data=SimpleNamespace(to_dict=lambda: {'license': 'apache-2.0'}), config=config('qwen3'), last_modified=None),
        SimpleNamespace(id='x/gguf-only', downloads=5, likes=0, gated=False, safetensors=None, card_data=None,
                        config=config('llama'), last_modified=None),
        SimpleNamespace(id='x/gpt2-bn', downloads=1, likes=0, gated='auto', safetensors=SimpleNamespace(total=1),
                        card_data=None, config=config('gpt2'), last_modified=None)]
    found = importer.search('bangla', '3B', 'downloads', True, 10)
    assert [m['supported'] for m in found] == [True, False, False] and found[0]['license'] == 'apache-2.0'
    assert found[1]['problems'] == ['No safetensors weights.'] and found[2]['gated'] is True
    options = api.calls[0]
    assert options['num_parameters'] == 'max:3B' and options['filter'] == 'bn' and options['pipeline_tag'] == 'text-generation'


def test_endpoints(test_database, tmp_path, monkeypatch, api):
    monkeypatch.setenv('STUDIO_DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.setenv('HF_TOKEN', TOKEN)
    api._whoami = 'mahin'
    with TestClient(create_app(test_database, enable_worker=False)) as client:
        status = client.get('/api/hugging-face')
        assert status.json() == {'tokenConfigured': True, 'user': 'mahin'} and TOKEN not in status.text
        assert client.get('/api/base-model-search', params={'maxParameters': '5B'}).status_code == 422
        assert client.get('/api/base-model-search', params={'q': 'qwen', 'sort': 'likes'}).json() == []
