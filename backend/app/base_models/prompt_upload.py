"""Upload a prompt set for the zero-shot bake-off (Step 15 Phase C).

A prompt set is a JSON file in <data>/prompt-sets/. Uploads may use a simple
layout (question, excerpt, source, clause, answer) and the chat prompts are
built here with the same template the bake-off and fine-tuning use. Files are
written once under a new name and never overwritten, so earlier bake-off
results keep pointing at the exact questions they used.

Excerpts that are found verbatim in a manual section assigned to the final
test are refused: the final test stays sealed until Phase F.
"""
import json
import os
import re
from pathlib import Path

from ..datasets.storage import DatasetError
from ..sft import sources, template
from .bakeoff import PROMPT_FILE, list_prompt_sets, prompt_sets_folder

NAME = re.compile(r'^[a-z0-9][a-z0-9-]{0,59}$')
ITEM_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
MAX_ITEMS = 1000
MAX_BYTES = 5 * 1024 * 1024
KINDS = ('answered', 'insufficient')

EXAMPLE = {
    'name': 'my-questions',
    'items': [
        {'question': 'বিশ্রামের ন্যূনতম সময় কত?', 'source': 'OM-A 7.5.2', 'clause': '7.5.2',
         'excerpt': 'Exact text copied from the manual…', 'answer': 'ন্যূনতম বিশ্রাম ১২ ঘণ্টা। (Clause: 7.5.2)'},
        {'question': 'এই অংশে জ্বালানির নিয়ম কী?', 'source': 'OM-A 7.5.2', 'kind': 'insufficient',
         'excerpt': 'Exact text copied from the manual that does not contain the answer…'},
    ],
}


def _text(item: dict, key: str, number: int, limit: int, required: bool = True) -> str:
    value = item.get(key)
    if value is None or (isinstance(value, str) and not value.strip()):
        if required:
            raise DatasetError(f'Question {number}: "{key}" is missing.')
        return ''
    if not isinstance(value, str):
        raise DatasetError(f'Question {number}: "{key}" must be text.')
    if len(value) > limit:
        raise DatasetError(f'Question {number}: "{key}" is longer than {limit} characters.')
    return value.strip()


def _excerpt_from_messages(item: dict, number: int) -> tuple[str, str]:
    """Read source label and excerpt back from an item that already has chat messages."""
    messages = item.get('messages')
    if not isinstance(messages, list):
        raise DatasetError(f'Question {number}: give "excerpt" (or chat "messages").')
    user = next((m.get('content') for m in messages if isinstance(m, dict) and m.get('role') == 'user'), None)
    match = re.fullmatch(r'SOURCE \((.*?)\):\n(.*)\n\nQUESTION: .*', user or '', re.S)
    if not match:
        raise DatasetError(f'Question {number}: the user message must look like "SOURCE (label):\\n…\\n\\nQUESTION: …".')
    return match[1], match[2]


def _family(catalog, plan: dict, excerpt: str, number: int) -> str | None:
    """The manual section the excerpt comes from, or None when it is not in the manuals."""
    try:
        _, family, _ = catalog.locate(excerpt)
    except DatasetError as exc:
        if str(exc).startswith('The excerpt was not found'):
            return None
        raise DatasetError(f'Question {number}: {exc}') from None
    split = plan.get('assignments', {}).get(family, sources.PROPOSED_SPLITS.get(family, 'train'))
    if split == 'test':
        raise DatasetError(f'Question {number}: the excerpt comes from {family}, which is reserved for the final test. '
                           'Use another section so the final test stays unseen.')
    return family


def normalize(data, catalog, plan: dict) -> dict:
    """Validate an uploaded prompt set and return it in the stored layout."""
    if not isinstance(data, dict):
        raise DatasetError('The file must be a JSON object with "name" and "items".')
    name = data.get('name')
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise DatasetError('"name" must be 1–60 lowercase letters, digits or hyphens, for example "my-questions".')
    version = data.get('version')
    if version is not None and (isinstance(version, bool) or not isinstance(version, int) or not 1 <= version <= 9999):
        raise DatasetError('"version" must be a whole number from 1 to 9999, or left out.')
    items = data.get('items')
    if not isinstance(items, list) or not items:
        raise DatasetError('"items" must be a non-empty list of questions.')
    if len(items) > MAX_ITEMS:
        raise DatasetError(f'A prompt set can hold at most {MAX_ITEMS} questions.')
    reply = data.get('insufficientReply', template.INSUFFICIENT_REPLY)
    if reply != template.INSUFFICIENT_REPLY:
        raise DatasetError('"insufficientReply" must match the studio template. Leave it out.')

    stored, seen = [], set()
    for number, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            raise DatasetError(f'Question {number} must be an object.')
        kind = item.get('kind', 'answered')
        if kind not in KINDS:
            raise DatasetError(f'Question {number}: "kind" must be "answered" or "insufficient".')
        identifier = item.get('id', f'{name}-{number:03d}')
        if not isinstance(identifier, str) or not ITEM_ID.fullmatch(identifier):
            raise DatasetError(f'Question {number}: "id" may use letters, digits, ".", "_" and "-" (up to 64).')
        if identifier in seen:
            raise DatasetError(f'Question {number}: id "{identifier}" is used twice.')
        seen.add(identifier)
        question = _text(item, 'question', number, 2000)
        if 'excerpt' in item:
            excerpt = _text(item, 'excerpt', number, 12000)
            label = _text(item, 'source', number, 120, required=False) or _text(item, 'sourceLabel', number, 120, required=False) or 'Manual'
        else:
            label, excerpt = _excerpt_from_messages(item, number)
        if len(excerpt) < 20:
            raise DatasetError(f'Question {number}: the excerpt is too short (at least 20 characters).')
        clause = _text(item, 'clause', number, 40, required=kind == 'answered')
        entry = {'id': identifier, 'kind': kind, 'question': question, 'sourceLabel': label, 'clause': clause,
                 'family': _family(catalog, plan, excerpt, number),
                 'messages': template.messages(label, excerpt, question)}
        if kind == 'insufficient':
            entry['expected'] = template.INSUFFICIENT_REPLY
        else:
            facts = item.get('facts')
            answer = _text(item, 'answer', number, 4000, required=False) or _text(item, 'reference', number, 4000, required=False)
            if facts is not None:
                if not isinstance(facts, list) or not facts or not all(isinstance(f, str) and f.strip() for f in facts):
                    raise DatasetError(f'Question {number}: "facts" must be a non-empty list of text patterns.')
                for pattern in facts:
                    try:
                        re.compile(pattern)
                    except re.error as exc:
                        raise DatasetError(f'Question {number}: fact pattern "{pattern[:40]}" is not valid ({exc}).') from None
                entry['facts'] = facts
            elif answer:
                entry['reference'], entry['clauses'] = answer, [clause]
            else:
                raise DatasetError(f'Question {number}: give the expected "answer" (or "facts" patterns).')
            entry['expected'] = _text(item, 'expected', number, 4000, required=False) or answer or ' · '.join(facts)
        stored.append(entry)

    provenance = data.get('provenance') if isinstance(data.get('provenance'), dict) else {}
    return {'name': name, 'version': version, 'templateVersion': template.TEMPLATE_VERSION,
            'system': template.SYSTEM, 'insufficientReply': template.INSUFFICIENT_REPLY,
            'provenance': {**provenance, 'reviewStatus': 'uploaded'}, 'items': stored}


def save(root: Path, data, catalog, plan: dict) -> dict:
    """Write a new prompt set file. Never overwrites: a taken version gets the next free number."""
    prompt_set = normalize(data, catalog, plan)
    folder = prompt_sets_folder(root)
    folder.mkdir(parents=True, exist_ok=True)
    taken = {p.get('version') for p in list_prompt_sets(root) if p.get('name') == prompt_set['name']}
    requested = prompt_set['version']
    if requested is not None and (requested in taken or (folder / f"{prompt_set['name']}-v{requested}.json").exists()):
        raise DatasetError(f"{prompt_set['name']} v{requested} already exists. Give a new version number or leave it out.")
    version = requested or 1
    while version in taken or (folder / f"{prompt_set['name']}-v{version}.json").exists():
        version += 1
    prompt_set['version'] = version
    path = folder / f"{prompt_set['name']}-v{version}.json"
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(prompt_set, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    with open(temporary, 'rb') as handle:
        os.fsync(handle.fileno())
    os.link(temporary, path)  # Fails instead of overwriting if the name was taken meanwhile.
    temporary.unlink()
    unverified = sum(item['family'] is None for item in prompt_set['items'])
    return {**next(p for p in list_prompt_sets(root) if p['file'] == path.name), 'unverifiedExcerpts': unverified}


def delete(root: Path, file: str) -> None:
    path = prompt_sets_folder(root) / file
    if not PROMPT_FILE.fullmatch(file or '') or not path.is_file():
        raise DatasetError('Prompt set not found.')
    path.unlink()
