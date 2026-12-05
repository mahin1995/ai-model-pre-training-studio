"""Training-runtime helper: token preview and length check for source-qa-chat-v1 examples.

Usage: python -m app.sft.preview_process <request.json>
Request: {modelDirectory, maxLength, preview: [turns] | null, conversations: [[turns], ...]}
Prints one JSON line.
"""
import json
import sys


def main(path):
    request = json.loads(open(path, encoding='utf-8').read())
    from transformers import AutoTokenizer
    from .chat_format import FormatError, encode
    tokenizer = AutoTokenizer.from_pretrained(request['modelDirectory'], local_files_only=True, trust_remote_code=False)
    result = {'templateSha256': None, 'eosToken': tokenizer.eos_token}
    if request.get('preview'):
        try:
            encoded = encode(tokenizer, request['preview'], request['maxLength'])
            pieces = tokenizer.convert_ids_to_tokens(encoded['input_ids'])
            result['preview'] = {**{k: encoded[k] for k in ('promptTokens', 'supervisedTokens', 'totalTokens')},
                                 'tokens': [{'id': i, 'piece': p, 'text': tokenizer.decode([i]), 'supervised': l != -100}
                                            for i, p, l in zip(encoded['input_ids'], pieces, encoded['labels'])]}
        except FormatError as exc:
            result['preview'] = {'error': str(exc)}
    lengths, rejected = [], []
    for index, turns in enumerate(request.get('conversations') or []):
        try:
            lengths.append(encode(tokenizer, turns, request['maxLength'])['totalTokens'])
        except FormatError as exc:
            rejected.append({'index': index, 'error': str(exc)})
    if request.get('conversations'):
        ordered = sorted(lengths)
        result['lengths'] = {'count': len(lengths), 'rejected': rejected,
                             'max': ordered[-1] if ordered else None,
                             'p95': ordered[int(0.95 * (len(ordered) - 1))] if ordered else None,
                             'mean': round(sum(ordered) / len(ordered), 1) if ordered else None}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception as exc:  # Report, never hang the API.
        print(json.dumps({'error': f'{type(exc).__name__}: {exc}'[:500]}))
        sys.exit(1)
