"""Apply a base model's chat template with assistant-only loss masks (Step 15 Phase D).

Runs in the training runtime (needs a Transformers tokenizer). Used by the
preview endpoint and, in Phase E, by LoRA training, so both see the same tokens.

The prompt is rendered with add_generation_prompt=True and the full
conversation without it; the prompt must be an exact token prefix of the full
conversation. Every prompt token and padding position is masked (-100). The
answer is supervised up to and including the first end-of-turn token after it;
anything the template adds after that (such as a trailing newline) is masked.
"""

IGNORE = -100


class FormatError(ValueError):
    pass


def render(tokenizer, turns, generation_prompt):
    return tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=generation_prompt,
                                         enable_thinking=False)


def end_of_turn_ids(tokenizer):
    """Token IDs that close an assistant turn: the EOS token and common chat end markers present in the vocabulary."""
    ids = set()
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    vocab = tokenizer.get_vocab()
    for marker in ('<|im_end|>', '<|eot_id|>', '<end_of_turn>', '<|end|>'):
        if marker in vocab:
            ids.add(vocab[marker])
    return ids


def encode(tokenizer, turns, max_length):
    """Return input_ids, labels and attention_mask (unpadded) for one conversation ending in an assistant turn."""
    if not turns or turns[-1]['role'] != 'assistant':
        raise FormatError('The conversation must end with the assistant answer.')
    prompt_text = render(tokenizer, turns[:-1], True)
    full_text = render(tokenizer, turns, False)
    if not full_text.startswith(prompt_text):
        raise FormatError('The chat template does not render the prompt as a prefix of the conversation.')
    prompt = tokenizer(prompt_text, add_special_tokens=False)['input_ids']
    full = tokenizer(full_text, add_special_tokens=False)['input_ids']
    if full[:len(prompt)] != prompt:
        raise FormatError('Prompt tokens change when the answer is appended; the boundary is not clean.')
    answer = full[len(prompt):]
    ends = end_of_turn_ids(tokenizer)
    stop = next((i for i, token in enumerate(answer) if token in ends), None)
    if stop is None:
        raise FormatError('The chat template does not close the assistant turn with an end-of-turn token.')
    if stop == 0:
        raise FormatError('The answer is empty.')
    supervised = answer[:stop + 1]
    labels = [IGNORE] * len(prompt) + supervised + [IGNORE] * (len(answer) - stop - 1)
    if len(full) > max_length:
        raise FormatError(f'The example needs {len(full)} tokens, more than the {max_length}-token limit. '
                          'It is rejected rather than truncated.')
    return {'input_ids': full, 'labels': labels, 'attention_mask': [1] * len(full),
            'promptTokens': len(prompt), 'supervisedTokens': len(supervised), 'totalTokens': len(full)}


def pad(encoded, length, pad_id):
    """Right-pad to `length`; padding is masked in labels and attention."""
    extra = length - len(encoded['input_ids'])
    if extra < 0:
        raise FormatError('The example is longer than the padded length.')
    return {'input_ids': encoded['input_ids'] + [pad_id] * extra, 'labels': encoded['labels'] + [IGNORE] * extra,
            'attention_mask': encoded['attention_mask'] + [0] * extra}
