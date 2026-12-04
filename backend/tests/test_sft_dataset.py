"""Phase D Q&A dataset: source families, drafts, review, split plan and publication."""
import json
import os

import pytest
from fastapi.testclient import TestClient

from app.datasets.storage import DatasetError
from app.main import create_app
from app.sft import sources
from app.sft.template import INSUFFICIENT_REPLY, SYSTEM

SECTION7 = """# Section 7: Flight and Duty Time

## 7.5 Flight Time Specification Scheme

### 7.5.1 Home Base
The home base of all crew members is HSIA, Dhaka. When the home base changes, crew get 72 hours of rest.

## 7.8 USBA Policy on Rest Period
Minimum rest before a flight duty period is 12 hours or the length of the preceding duty, whichever is greater.

---
<a id="p9"></a>
**PDF page 9**
Rest away from base is at least 10 hours.
"""
OMD = """# OM-D

# Section 1

### 1.4 DUTIES AND RESPONSIBILITIES
#### 1.4.6 Instructors
Instructors conduct training according to the approved syllabus and record every session.

### 1.5 TRAINING AND QUALIFICATIONS
#### 1.5.1 Instructor qualifications
An instructor must hold a valid licence and complete the instructor course before teaching.

# Section 3

#### 3.8.1 Purpose
Recurrent training keeps every pilot proficient and is completed every twelve months.
"""
SUMMARY = "# OM-D Training Summary\n\nRecurrent training every twelve months, summarised for planning purposes.\n"

REST = 'Minimum rest before a flight duty period is 12 hours or the length of the preceding duty, whichever is greater.'
HOME = 'The home base of all crew members is HSIA, Dhaka. When the home base changes, crew get 72 hours of rest.'
INSTRUCTORS = 'Instructors conduct training according to the approved syllabus and record every session.'
QUALIFY = 'An instructor must hold a valid licence and complete the instructor course before teaching.'
RECURRENT = 'Recurrent training keeps every pilot proficient and is completed every twelve months.'


def answered(excerpt, question, answer, clause, label='OM-A 7.8', **extra):
    return {'kind': 'answered', 'question': question, 'excerpt': excerpt, 'answer': f'{answer} (Clause: {clause})',
            'clauses': [clause], 'sourceLabel': label, 'draftedBy': 'claude-opus-5-5', **extra}


def insufficient(excerpt, question, label='OM-A 7.8'):
    return {'kind': 'insufficient', 'question': question, 'excerpt': excerpt, 'answer': INSUFFICIENT_REPLY,
            'clauses': [], 'sourceLabel': label, 'draftedBy': 'claude-opus-5-5'}


GOOD = [
    answered(REST, 'ফ্লাইট ডিউটির আগে ন্যূনতম বিশ্রাম কত?', 'ন্যূনতম বিশ্রাম ১২ ঘণ্টা অথবা আগের ডিউটির সমান, যেটি বেশি', '7.8'),
    insufficient(REST, 'মাসিক সর্বোচ্চ ফ্লাইট টাইম কত?'),
    answered(HOME, 'হোম বেস কোথায়?', 'সব ক্রুর হোম বেস HSIA, ঢাকা', '7.5.1', label='OM-A 7.5.1'),
    answered(QUALIFY, 'প্রশিক্ষক হতে কী লাগে?', 'বৈধ লাইসেন্স এবং ইনস্ট্রাক্টর কোর্স সম্পন্ন করতে হবে', '1.5.1', label='OM-D 1.5.1'),
    answered(RECURRENT, 'রিকারেন্ট ট্রেনিং কত দিন পর পর?', 'প্রতি বারো মাসে রিকারেন্ট ট্রেনিং সম্পন্ন করতে হয়', '3.8.1', label='OM-D 3.8.1'),
]


@pytest.fixture
def studio(test_database, tmp_path, monkeypatch):
    docs = tmp_path / 'doc'
    docs.mkdir()
    (docs / 'Section_7_Flight_and_Duty_Time.md').write_text(SECTION7, encoding='utf-8')
    (docs / 'OM-D_Full_English.md').write_text(OMD, encoding='utf-8')
    (docs / 'OM-D_Training_Summary.md').write_text(SUMMARY, encoding='utf-8')
    monkeypatch.setenv('STUDIO_DATA_DIR', str(tmp_path / 'data'))
    monkeypatch.setenv('STUDIO_SOURCE_DIR', str(docs))
    with TestClient(create_app(test_database, enable_worker=False)) as client:
        with client.app.state.pool.connection() as conn:
            conn.execute('DELETE FROM sft_examples')
            conn.execute('DELETE FROM sft_settings')
            conn.execute('DELETE FROM sft_versions')
        yield client


def write_drafts(client, drafts, name='batch-001.jsonl'):
    folder = client.app.state.data_root / 'sft-drafts'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(''.join(json.dumps(d, ensure_ascii=False) + '\n' for d in drafts), encoding='utf-8')
    return name


def imported(client, drafts=GOOD):
    response = client.post(f'/api/sft/draft-files/{write_drafts(client, drafts)}/import')
    assert response.status_code == 200, response.text
    return {e['question']: e for e in client.get('/api/sft/examples').json()}


def approve(client, example, reviewer='Mahin'):
    response = client.post(f"/api/sft/examples/{example['id']}/review",
                           json={'revision': example['revision'], 'decision': 'approve', 'reviewer': reviewer})
    assert response.status_code == 200, response.text
    return response.json()


def confirm_plan(client, assignments=None):
    response = client.put('/api/sft/split-plan', json={'assignments': assignments or {}, 'confirm': True, 'reviewer': 'Mahin'})
    assert response.status_code == 200, response.text


# --- Source catalog ---------------------------------------------------------------------------------------

def test_families_come_from_where_the_excerpt_is_found(studio):
    catalog = sources.load(studio.app.state.source_root)
    families = {f['family'] for f in catalog.families()}
    assert {'OM-A 7.5', 'OM-A 7.8', 'OM-D 1.4', 'OM-D 1.5', 'OM-D 3.8', 'OM-D Training Summary', 'PPC Rule'} <= families
    assert catalog.locate(REST)[1] == 'OM-A 7.8' and catalog.locate(INSTRUCTORS)[1] == 'OM-D 1.4'
    # Page markers from PDF conversion are not part of the quoted text.
    assert catalog.locate(REST + '\n\nRest away from base is at least 10 hours.')[1] == 'OM-A 7.8'
    with pytest.raises(DatasetError, match='not found verbatim'):
        catalog.locate(REST.replace('12 hours', '11 hours'))
    with pytest.raises(DatasetError, match='spans two families'):
        catalog.locate('record every session.\n\n### 1.5 TRAINING AND QUALIFICATIONS\n#### 1.5.1 Instructor qualifications')


def test_proposed_split_plan_reserves_test_and_validation_families(studio):
    plan = {f['family']: f for f in studio.get('/api/sft/split-plan').json()['families']}
    assert plan['OM-A 7.5']['split'] == 'validation' and plan['OM-D 1.4']['split'] == 'validation'
    assert plan['OM-D 3.8']['split'] == 'test' and plan['PPC Rule']['split'] == 'test'
    assert plan['OM-D Training Summary']['split'] == 'excluded' and plan['OM-A 7.8']['split'] == 'train'


# --- Drafts and review ------------------------------------------------------------------------------------

def test_drafts_are_validated_on_import_and_duplicates_skipped(studio):
    bad = [
        {**GOOD[0], 'kind': 'maybe'},
        {**GOOD[0], 'question': 'নতুন প্রশ্ন?', 'excerpt': REST.replace('12', '11')},
        {**GOOD[0], 'question': 'আরেক প্রশ্ন?', 'answer': 'উত্তর ক্লজ ছাড়া'},
        {**insufficient(REST, 'অন্য প্রশ্ন?'), 'answer': 'জানি না'},
        {**insufficient(SUMMARY.split('\n\n')[1], 'সারাংশ প্রশ্ন?'), 'sourceLabel': 'Summary'},
        GOOD[0],
    ]
    name = write_drafts(studio, GOOD + bad)
    result = studio.post(f'/api/sft/draft-files/{name}/import').json()
    assert result['created'] == len(GOOD) and result['duplicates'] == 1
    errors = {p['line']: p['error'] for p in result['problems']}
    assert sorted(errors) == [6, 7, 8, 9, 10]
    assert 'not found verbatim' in errors[7] and 'Clause' in errors[8] and 'exactly' in errors[9] and 'excluded' in errors[10]
    files = studio.get('/api/sft/draft-files').json()
    assert files[0]['file'] == name and files[0]['imported'] == len(GOOD)
    assert studio.post('/api/sft/draft-files/../x.jsonl/import').status_code == 404


def test_edits_keep_the_original_draft_and_return_approved_examples_to_review(studio):
    example = imported(studio)['ফ্লাইট ডিউটির আগে ন্যূনতম বিশ্রাম কত?']
    assert example['status'] == 'draft' and example['family'] == 'OM-A 7.8' and example['split'] == 'train'
    approved = approve(studio, example)
    assert approved['status'] == 'approved' and approved['reviews'][-1]['by'] == 'Mahin'
    stale = studio.patch(f"/api/sft/examples/{example['id']}", json={'revision': example['revision'], 'question': 'x?'})
    assert stale.status_code == 409
    edited = studio.patch(f"/api/sft/examples/{example['id']}", json={'revision': approved['revision'], 'question': 'বিশ্রাম কত ঘণ্টা?'})
    assert edited.status_code == 200
    body = edited.json()
    assert body['status'] == 'draft' and body['edited'] and body['draft']['question'] == example['question']
    invalid = studio.patch(f"/api/sft/examples/{example['id']}", json={'revision': body['revision'], 'answer': 'no clause'})
    assert invalid.status_code == 422 and 'Clause' in invalid.json()['detail']
    approved = approve(studio, body)
    assert approved['reviews'][-1]['edited'] is True


def test_review_needs_a_reviewer_and_passing_checks(studio):
    example = imported(studio)['ফ্লাইট ডিউটির আগে ন্যূনতম বিশ্রাম কত?']
    missing = studio.post(f"/api/sft/examples/{example['id']}/review", json={'revision': example['revision'], 'decision': 'approve', 'reviewer': ''})
    assert missing.status_code == 422
    # Excluding the family afterwards blocks approval of its examples.
    studio.put('/api/sft/split-plan', json={'assignments': {'OM-A 7.8': 'excluded'}})
    blocked = studio.post(f"/api/sft/examples/{example['id']}/review", json={'revision': example['revision'], 'decision': 'approve', 'reviewer': 'M'})
    assert blocked.status_code == 422 and 'excluded' in blocked.json()['detail']
    rejected = studio.post(f"/api/sft/examples/{example['id']}/review", json={'revision': example['revision'], 'decision': 'reject', 'reviewer': 'M', 'notes': 'off-topic'})
    assert rejected.status_code == 200 and rejected.json()['status'] == 'rejected'


def test_split_plan_needs_every_split_and_a_named_confirmation(studio):
    assert studio.put('/api/sft/split-plan', json={'assignments': {'OM-A 7.5': 'train', 'OM-A 4.4': 'train', 'OM-D 1.4': 'train'}}).status_code == 422
    assert studio.put('/api/sft/split-plan', json={'assignments': {'Nope': 'train'}}).status_code == 422
    assert studio.put('/api/sft/split-plan', json={'assignments': {}, 'confirm': True}).status_code == 422
    confirm_plan(studio)
    assert studio.get('/api/sft/split-plan').json()['confirmed']['by'] == 'Mahin'


# --- Publication ------------------------------------------------------------------------------------------

def test_publication_splits_by_family_and_writes_an_immutable_version(studio):
    examples = imported(studio)
    for example in examples.values():
        approve(studio, example)
    assert studio.post('/api/sft/versions', json={'reviewer': 'Mahin'}).status_code == 409  # Plan not confirmed.
    confirm_plan(studio)
    response = studio.post('/api/sft/versions', json={'reviewer': 'Mahin', 'note': 'pilot'})
    assert response.status_code == 201, response.text
    manifest = response.json()['manifest']
    splits = manifest['splits']
    assert splits['train']['families'] == ['OM-A 7.8', 'OM-D 1.5'] and splits['train']['examples'] == 3
    assert splits['validation']['families'] == ['OM-A 7.5'] and splits['test']['families'] == ['OM-D 3.8']
    assert splits['train']['insufficient'] == 1 and manifest['templateVersion'] == 'source-qa-chat-v1'
    folder = studio.app.state.data_root / 'sft' / 'versions' / response.json()['id']
    records = [json.loads(line) for line in (folder / 'train.jsonl').read_text(encoding='utf-8').splitlines()]
    assert {r['family'] for r in records} == {'OM-A 7.8', 'OM-D 1.5'}
    record = next(r for r in records if r['kind'] == 'answered' and r['family'] == 'OM-A 7.8')
    assert [m['role'] for m in record['messages']] == ['system', 'user', 'assistant'] and record['messages'][0]['content'] == SYSTEM
    assert record['messages'][1]['content'].startswith('SOURCE (OM-A 7.8):\n') and record['provenance']['reviewedBy'] == 'Mahin'
    assert record['sourceRevision']['file'] == 'Section_7_Flight_and_Duty_Time.md' and len(record['sourceRevision']['sha256']) == 64
    assert not os.access(folder / 'train.jsonl', os.W_OK) or os.geteuid() == 0
    again = studio.post('/api/sft/versions', json={'reviewer': 'Mahin'}).json()
    assert again['version'] == 2 and [v['version'] for v in studio.get('/api/sft/versions').json()] == [2, 1]
    summary = studio.get('/api/sft/summary').json()
    assert summary['splits']['train']['approved'] == 3 and summary['planConfirmed']


def test_the_same_question_cannot_cross_splits(studio):
    question = 'প্রশিক্ষকের দায়িত্ব কী?'
    imported(studio, GOOD + [
        answered(INSTRUCTORS, question, 'অনুমোদিত সিলেবাস অনুযায়ী প্রশিক্ষণ দেওয়া', '1.4.6', label='OM-D 1.4.6'),
        answered(QUALIFY, question, 'বৈধ লাইসেন্স রাখা', '1.5.1', label='OM-D 1.5.1')])
    for example in studio.get('/api/sft/examples').json():
        approve(studio, example)
    confirm_plan(studio)
    response = studio.post('/api/sft/versions', json={'reviewer': 'Mahin'})
    assert response.status_code == 409 and 'appears in both' in response.json()['detail']


def test_preview_requires_an_imported_base(studio):
    response = studio.post('/api/sft/preview', json={'baseModelId': '00000000-0000-0000-0000-000000000000'})
    assert response.status_code == 404
