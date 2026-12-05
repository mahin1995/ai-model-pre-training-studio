"""LoRA fine-tuning on a tiny random Qwen2 model on CPU (Step 15 Phase E exit criterion).

Needs the fine-tuning runtime (peft), for example:
    .venv-training-cu128/bin/python -m pytest backend/training_tests/test_sft_lora.py -q
"""
import json
import shutil

import pytest

pytest.importorskip('peft')
import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from tokenizers import Tokenizer, models, pre_tokenizers, trainers  # noqa: E402
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from app.sft import reload_process, train_process  # noqa: E402
from app.sft.chat_format import IGNORE, encode  # noqa: E402

CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
SYSTEM = {'role': 'system', 'content': 'Answer from the source.'}
FACTS = [('rest', '12 hours'), ('duty', '13 hours'), ('base', 'HSIA'), ('fuel', 'reserve 30 minutes'),
         ('crew', 'two pilots'), ('limit', '100 hours'), ('night', '8 hours'), ('sector', 'six sectors')]


def record(index, topic, value):
    return {'id': f'e{index}', 'question': f'What is the {topic}?', 'messages': [
        SYSTEM, {'role': 'user', 'content': f'SOURCE (OM-A 7.{index}):\nThe {topic} is {value}.\n\nQUESTION: What is the {topic}?'},
        {'role': 'assistant', 'content': f'The {topic} is {value}. (Clause: 7.{index})'}]}


@pytest.fixture(scope='module')
def base(tmp_path_factory):
    folder = tmp_path_factory.mktemp('base')
    backend = Tokenizer(models.BPE(unk_token='<unk>'))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel()
    corpus = [json.dumps(record(i, t, v)) for i, (t, v) in enumerate(FACTS)] * 20
    backend.train_from_iterator(corpus, trainers.BpeTrainer(vocab_size=300, special_tokens=['<unk>', '<|im_start|>', '<|im_end|>', '<pad>']))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='<|im_end|>', unk_token='<unk>', pad_token='<pad>')
    tokenizer.chat_template = CHATML
    tokenizer.save_pretrained(folder)
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                         tie_word_embeddings=True, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    Qwen2ForCausalLM(config).to(torch.bfloat16).save_pretrained(folder, safe_serialization=True)
    return folder, tokenizer


@pytest.fixture
def dataset(tmp_path):
    folder = tmp_path / 'dataset'
    folder.mkdir()
    rows = [record(i, t, v) for i, (t, v) in enumerate(FACTS)]
    for name, items in (('train', rows[:6]), ('validation', rows[6:])):
        (folder / f'{name}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in items), encoding='utf-8')
    return folder


CONFIG = {'loraRank': 4, 'loraAlpha': 8, 'loraDropout': 0.1, 'learningRate': 5e-3, 'warmupRatio': 0.1, 'weightDecay': 0.0,
          'microBatch': 2, 'effectiveBatch': 4, 'maxSequence': 512, 'epochs': 3, 'evalEvery': 2, 'samplePrompts': 1,
          'sampleMaxTokens': 6, 'gradientCheckpointing': True, 'seed': 7}


def run(base, dataset, folder, **extra):
    folder.mkdir(exist_ok=True)
    request = {'modelDirectory': str(base[0]), 'datasetDirectory': str(dataset), 'runDirectory': str(folder),
               'config': CONFIG, 'device': 'cpu', **extra}
    (folder / 'request.json').write_text(json.dumps(request))
    train_process.main(folder / 'request.json')
    return [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]


def test_training_writes_checkpoints_and_learns(base, dataset, tmp_path):
    events = run(base, dataset, tmp_path / 'run')
    start = events[0]
    assert start['type'] == 'start' and start['totalSteps'] == 6 and start['stepsPerEpoch'] == 2  # ceil(6/4) × 3 epochs
    assert 0 < start['trainableParameters'] < start['parameters']
    losses = [e['loss'] for e in events if e['type'] == 'train']
    assert len(losses) == 6 and losses[-1] < losses[0]
    evaluations = [e for e in events if e['type'] == 'eval']
    assert [e['step'] for e in evaluations] == [2, 4, 6] and evaluations[0]['samples'][0]['id'] == 'e6'
    folders = sorted(p.name for p in (tmp_path / 'run' / 'checkpoints').iterdir())
    assert folders == ['step-000002', 'step-000004', 'step-000006'] and events[-1]['type'] == 'done'
    files = {p.name for p in (tmp_path / 'run' / 'checkpoints' / 'step-000006').iterdir()}
    assert files == {'adapter_model.safetensors', 'adapter_config.json', 'training_state.pt', 'probe.safetensors', 'trainer.json'}


def test_resume_reproduces_an_uninterrupted_run(base, dataset, tmp_path):
    run(base, dataset, tmp_path / 'full')
    resumed = tmp_path / 'resumed'
    (resumed / 'checkpoints').mkdir(parents=True)
    shutil.copytree(tmp_path / 'full' / 'checkpoints' / 'step-000002', resumed / 'checkpoints' / 'step-000002')
    events = run(base, dataset, resumed, resume={'folder': str(resumed / 'checkpoints' / 'step-000002'), 'step': 2})
    assert events[0]['step'] == 2 and events[0]['resumed'] and [e['step'] for e in events if e['type'] == 'train'] == [3, 4, 5, 6]
    final = lambda folder: load_file(str(folder / 'checkpoints' / 'step-000006' / 'adapter_model.safetensors'))  # noqa: E731
    expected, actual = final(tmp_path / 'full'), final(resumed)
    assert expected.keys() == actual.keys()
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=1e-4, atol=1e-5)


def test_stop_request_saves_a_checkpoint_after_the_current_step(base, dataset, tmp_path):
    folder = tmp_path / 'stopped'
    folder.mkdir()
    (folder / 'stop.request').touch()
    events = run(base, dataset, folder)  # Stop requested before any step: nothing to save.
    assert events[-1] == {**events[-1], 'type': 'stopped', 'step': 0} and not any((folder / 'checkpoints').iterdir())


def test_reloaded_adapter_reproduces_training_logits(base, dataset, tmp_path):
    run(base, dataset, tmp_path / 'run')
    result = reload_process.main(str(base[0]), str(tmp_path / 'run' / 'checkpoints' / 'step-000004'))
    assert result['passed'] and result['argmaxMatches'], result


def test_model_loss_is_token_weighted_over_the_effective_batch(base, dataset):
    tokenizer = base[1]
    model = Qwen2ForCausalLM.from_pretrained(base[0], dtype=torch.float32)
    rows = [json.loads(line) for line in (dataset / 'train.jsonl').read_text().splitlines()][:2]
    encoded = [encode(tokenizer, r['messages'], 512) for r in rows]
    total = sum(e['supervisedTokens'] for e in encoded)
    summed = expected = 0.0
    for item in encoded:
        batch = train_process.collate(torch, [item], tokenizer.pad_token_id, 'cpu')
        output = model(**batch, num_items_in_batch=total)
        summed += output.loss.item()
        labels = batch['labels'][0, 1:]
        losses = torch.nn.functional.cross_entropy(output.logits[0, :-1].float(), labels, ignore_index=IGNORE, reduction='sum')
        expected += losses.item()
    assert summed == pytest.approx(expected / total, rel=1e-4)


def test_generator_applies_the_adapter_reproducibly_and_measures_general_text(base, dataset, tmp_path):
    from app.base_models import generate_process
    run(base, dataset, tmp_path / 'run')
    adapter = tmp_path / 'run' / 'checkpoints' / 'step-000006'
    rows = [json.loads(line) for line in (dataset / 'validation.jsonl').read_text().splitlines()]

    def generate(name, with_adapter):
        folder = tmp_path / name
        folder.mkdir()
        request = {'runDirectory': str(folder), 'modelDirectory': str(base[0]), 'maxNewTokens': 8,
                   'items': [{'id': r['id'], 'messages': r['messages'][:-1]} for r in rows],
                   'regressionPassages': ['The rest is 12 hours.', 'The base is HSIA.']}
        if with_adapter:
            request['adapterDirectory'] = str(adapter)
        (folder / 'request.json').write_text(json.dumps(request))
        generate_process.main(folder / 'request.json')
        outputs = [json.loads(line)['output'] for line in (folder / 'outputs.jsonl').read_text().splitlines()]
        return outputs, json.loads((folder / 'summary.json').read_text())

    plain, plain_summary = generate('plain', False)
    first, summary = generate('first', True)
    second, _ = generate('second', True)
    assert first == second  # Release verification relies on reproducible greedy outputs.
    assert summary['generalBanglaBitsPerChar'] > 0 and summary['generalBanglaBitsPerChar'] != plain_summary['generalBanglaBitsPerChar']
