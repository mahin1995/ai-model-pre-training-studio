"""Upload prompt sets for the zero-shot bake-off (Step 15 Phase C)."""
import json

from app.base_models import bakeoff, scoring
from app.sft.template import INSUFFICIENT_REPLY, SYSTEM
from test_sft_dataset import HOME, RECURRENT, REST, studio  # noqa: F401  (fixture)


def upload(client, data):
    return client.post('/api/prompt-sets', content=json.dumps(data, ensure_ascii=False).encode('utf-8'))


SIMPLE = {'name': 'my-questions', 'items': [
    {'question': 'ন্যূনতম বিশ্রাম কত?', 'source': 'OM-A 7.8', 'clause': '7.8', 'excerpt': REST,
     'answer': 'ন্যূনতম বিশ্রাম ১২ ঘণ্টা। (Clause: 7.8)'},
    {'question': 'হোম বেস কোথায়?', 'source': 'OM-A 7.5.1', 'clause': '7.5.1', 'excerpt': HOME, 'facts': ['HSIA']},
    {'question': 'জ্বালানির নিয়ম কী?', 'source': 'OM-A 7.8', 'kind': 'insufficient', 'excerpt': REST},
    {'question': 'Not from the manuals', 'clause': '1.1', 'excerpt': 'A paragraph written for this test only, not in any manual.',
     'answer': 'Anything'},
]}


def test_upload_builds_prompts_and_is_listed(studio):  # noqa: F811
    response = upload(studio, SIMPLE)
    assert response.status_code == 201, response.text
    saved = response.json()
    assert saved['file'] == 'my-questions-v1.json' and saved['items'] == 4 and saved['insufficient'] == 1
    assert saved['unverifiedExcerpts'] == 1
    assert 'my-questions-v1.json' in {p['file'] for p in studio.get('/api/prompt-sets').json()}
    stored = json.loads(bakeoff.prompt_set_path(studio.app.state.data_root, saved['file']).read_text(encoding='utf-8'))
    first, second, third, fourth = stored['items']
    assert first['messages'] == [{'role': 'system', 'content': SYSTEM},
                                 {'role': 'user', 'content': f'SOURCE (OM-A 7.8):\n{REST}\n\nQUESTION: ন্যূনতম বিশ্রাম কত?'}]
    assert first['family'] == 'OM-A 7.8' and first['reference'].startswith('ন্যূনতম') and first['clauses'] == ['7.8']
    assert second['facts'] == ['HSIA'] and 'reference' not in second and third['expected'] == INSUFFICIENT_REPLY
    assert fourth['family'] is None and fourth['sourceLabel'] == 'Manual' and stored['provenance']['reviewStatus'] == 'uploaded'
    # Every item can be scored by the bake-off.
    for item in stored['items']:
        scoring.score(item, {'output': 'HSIA ১২ (Clause: 7.8)', 'hitLimit': False, 'outputTokens': 3, 'seconds': 0.1},
                      stored['insufficientReply'])


def test_uploads_never_overwrite(studio):  # noqa: F811
    assert upload(studio, SIMPLE).json()['file'] == 'my-questions-v1.json'
    assert upload(studio, SIMPLE).json()['file'] == 'my-questions-v2.json'
    response = upload(studio, {**SIMPLE, 'version': 2})
    assert response.status_code == 422 and 'already exists' in response.json()['detail']
    assert upload(studio, {**SIMPLE, 'version': 7}).json()['file'] == 'my-questions-v7.json'


def test_final_test_sections_are_refused(studio):  # noqa: F811
    leaked = {'name': 'leak', 'items': [{'question': 'কত দিন পর পর?', 'clause': '3.8.1', 'excerpt': RECURRENT, 'answer': 'বারো মাস'}]}
    response = upload(studio, leaked)
    assert response.status_code == 422 and 'reserved for the final test' in response.json()['detail']
    assert not (studio.app.state.data_root / 'prompt-sets' / 'leak-v1.json').exists()


def test_invalid_files_are_explained(studio):  # noqa: F811
    cases = [
        (b'{not json', 'not valid'),
        (json.dumps({'name': 'Bad Name', 'items': SIMPLE['items']}).encode(), '"name"'),
        (json.dumps({'name': 'x', 'items': []}).encode(), 'non-empty'),
        (json.dumps({'name': 'x', 'items': [{'question': 'q', 'excerpt': REST, 'clause': '7.8'}]}).encode(), 'expected "answer"'),
        (json.dumps({'name': 'x', 'items': [{'question': 'q', 'excerpt': REST, 'clause': '7.8', 'facts': ['(']}]}).encode(), 'not valid'),
        (json.dumps({'name': 'x', 'items': [{'question': 'q', 'excerpt': 'short', 'answer': 'a', 'clause': '1'}]}).encode(), 'too short'),
        (json.dumps({'name': 'x', 'items': [{'question': 'q', 'excerpt': REST, 'answer': 'a'}]}).encode(), '"clause" is missing'),
        (json.dumps({'name': 'x', 'items': [{'id': 'a', 'question': 'q', 'excerpt': REST, 'kind': 'insufficient'}] * 2}).encode(), 'used twice'),
    ]
    for body, message in cases:
        response = studio.post('/api/prompt-sets', content=body)
        assert response.status_code == 422 and message in response.json()['detail'], (message, response.text)


def test_full_layout_from_the_build_script_is_accepted_and_delete_works(studio):  # noqa: F811
    item = {'id': 'dev-001', 'kind': 'answered', 'question': 'হোম বেস কোথায়?', 'clause': '7.5.1', 'facts': ['HSIA'],
            'expected': 'HSIA', 'messages': [{'role': 'system', 'content': SYSTEM},
                                             {'role': 'user', 'content': f'SOURCE (OM-A 7.5.1):\n{HOME}\n\nQUESTION: হোম বেস কোথায়?'}]}
    saved = upload(studio, {'name': 'aviation-dev', 'version': 3, 'insufficientReply': INSUFFICIENT_REPLY, 'items': [item]}).json()
    assert saved['file'] == 'aviation-dev-v3.json' and saved['unverifiedExcerpts'] == 0
    assert studio.delete('/api/prompt-sets/aviation-dev-v3.json').json() == {'deleted': True}
    assert studio.delete('/api/prompt-sets/aviation-dev-v3.json').status_code == 404
    assert studio.delete('/api/prompt-sets/..%2Fsecret.json').status_code == 404
    assert studio.get('/api/prompt-sets/example').json()['name'] == 'my-questions'
