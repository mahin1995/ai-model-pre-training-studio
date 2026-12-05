"""Prompt contract `source-qa-chat-v1` (Step 15 Phase D). Pure Python.

The same system prompt and user-turn layout as the Phase C bake-off, so a
fine-tuned model is measured against the zero-shot baseline on equal terms.
Imported by the API and by the training runtime; changing anything here needs
a new TEMPLATE_VERSION.
"""
import hashlib

TEMPLATE_VERSION = 'source-qa-chat-v1'
INSUFFICIENT_REPLY = 'প্রদত্ত অংশে এই প্রশ্নের উত্তর নেই।'
SYSTEM = (
    'You help a pilot study airline operations manuals. Answer only from the SOURCE excerpt in the user message. '
    'Write the answer in Bangla (Bengali script); keep abbreviations, technical terms and numbers as they appear in the source '
    'when that is clearer. Keep every condition and exception that applies. End with the clause you used, written as '
    '(Clause: <number>). If the excerpt does not contain the answer, reply exactly: '
    f'"{INSUFFICIENT_REPLY}" and nothing else.'
)
SYSTEM_SHA256 = hashlib.sha256(SYSTEM.encode('utf-8')).hexdigest()


def user_turn(source_label: str, excerpt: str, question: str) -> str:
    return f'SOURCE ({source_label}):\n{excerpt}\n\nQUESTION: {question}'


def messages(source_label: str, excerpt: str, question: str, answer: str | None = None) -> list[dict]:
    turns = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_turn(source_label, excerpt, question)}]
    if answer is not None:
        turns.append({'role': 'assistant', 'content': answer})
    return turns
