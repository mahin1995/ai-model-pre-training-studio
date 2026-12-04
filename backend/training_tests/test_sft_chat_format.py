"""Assistant-only loss masks for source-qa-chat-v1 with a ChatML-style template (Step 15 Phase D)."""
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

from app.sft.chat_format import IGNORE, FormatError, encode, pad
from app.sft.template import INSUFFICIENT_REPLY, messages

CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def tokenizer(template=CHATML):
    backend = Tokenizer(models.BPE(unk_token='<unk>'))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel()
    corpus = ['SOURCE excerpt QUESTION answer clause rest hours crew duty', INSUFFICIENT_REPLY, 'বিশ্রাম ১২ ঘণ্টা'] * 30
    backend.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=400, special_tokens=['<unk>', '<|im_start|>', '<|im_end|>', '<pad>']))
    result = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='<|im_end|>', unk_token='<unk>', pad_token='<pad>')
    result.chat_template = template
    return result


TURNS = messages('OM-A 7.8', '7.8 Rest: crew rest 12 hours.', 'বিশ্রাম কত?', 'বিশ্রাম ১২ ঘণ্টা (Clause: 7.8)')


def test_only_the_answer_and_its_end_of_turn_are_supervised():
    tok = tokenizer()
    encoded = encode(tok, TURNS, 4096)
    prompt = tok(tok.apply_chat_template(TURNS[:-1], tokenize=False, add_generation_prompt=True), add_special_tokens=False)['input_ids']
    answer = tok('বিশ্রাম ১২ ঘণ্টা (Clause: 7.8)', add_special_tokens=False)['input_ids']
    assert encoded['labels'][:len(prompt)] == [IGNORE] * len(prompt)
    supervised = [label for label in encoded['labels'] if label != IGNORE]
    assert supervised[:len(answer)] == answer  # The first supervised token is the first answer token.
    assert supervised[-1] == tok.convert_tokens_to_ids('<|im_end|>') and len(supervised) == len(answer) + 1
    assert encoded['labels'][-1] == IGNORE  # The template's trailing newline is not trained.
    assert encoded['supervisedTokens'] == len(answer) + 1 and encoded['promptTokens'] == len(prompt)


def test_padding_is_masked_and_overlong_examples_are_rejected():
    tok = tokenizer()
    encoded = encode(tok, TURNS, 4096)
    padded = pad(encoded, encoded['totalTokens'] + 5, tok.pad_token_id)
    assert padded['labels'][-5:] == [IGNORE] * 5 and padded['attention_mask'][-5:] == [0] * 5
    with pytest.raises(FormatError, match='rejected rather than truncated'):
        encode(tok, TURNS, encoded['totalTokens'] - 1)


def test_templates_without_a_clean_boundary_or_end_token_are_refused():
    with pytest.raises(FormatError, match='end-of-turn'):
        encode(tokenizer("{% for m in messages %}{{ m['content'] }}\n{% endfor %}"), TURNS, 4096)
    with pytest.raises(FormatError, match='prefix'):
        encode(tokenizer(CHATML.replace("<|im_start|>assistant\n{% endif %}", "ASSISTANT:{% endif %}")), TURNS, 4096)
    with pytest.raises(FormatError, match='end with the assistant'):
        encode(tokenizer(), TURNS[:-1], 4096)
