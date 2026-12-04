"""Offline load check for an imported base model, using a tiny local model."""
import json
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

BACKEND = Path(__file__).resolve().parents[1]


def tiny_model(path):
    backend = Tokenizer(models.BPE(unk_token='<unk>'))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel()
    backend.train_from_iterator(['hello world', 'reply with one short greeting'] * 20,
                                trainers.BpeTrainer(vocab_size=300, special_tokens=['<unk>', '<|im_end|>']))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='<|im_end|>', unk_token='<unk>')
    tokenizer.chat_template = ("{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
                               "{% if add_generation_prompt %}assistant: {% endif %}")
    tokenizer.save_pretrained(path)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
                                         eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.eos_token_id))
    model.save_pretrained(path, safe_serialization=True)
    return path


def run(path):
    process = subprocess.run([sys.executable, '-m', 'app.base_models.verify_process', str(path)], cwd=BACKEND,
                             env={'PATH': '/usr/bin:/bin', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONPATH': str(BACKEND)},
                             capture_output=True, text=True, timeout=300)
    return process.returncode, json.loads(process.stdout.strip().splitlines()[-1])


def test_tiny_model_loads_offline_and_generates(tmp_path):
    code, result = run(tiny_model(tmp_path / 'model'))
    assert code == 0 and result['loaded'] and result['generatedTokens'] >= 1
    assert result['parameters'] > 0 and result['promptTokens'] > 0 and result['dtype'] == 'bfloat16'


def test_corrupt_weights_fail_with_a_bounded_reason(tmp_path):
    path = tiny_model(tmp_path / 'model')
    (path / 'model.safetensors').write_bytes(b'not safetensors')
    code, result = run(path)
    assert code == 1 and result['loaded'] is False and len(result['error']) <= 330


def test_generation_writes_outputs_and_tokenizer_statistics(tmp_path):
    path = tiny_model(tmp_path / 'model')
    run_directory = tmp_path / 'run'
    run_directory.mkdir()
    request = {'runDirectory': str(run_directory), 'modelDirectory': str(path), 'maxNewTokens': 4,
               'items': [{'id': f'i{n}', 'messages': [{'role': 'system', 'content': 'Answer.'},
                                                      {'role': 'user', 'content': f'hello world {n}'}]} for n in range(2)],
               'banglaSamples': ['বিশ্রাম'], 'englishSamples': ['hello world']}
    (run_directory / 'request.json').write_text(json.dumps(request, ensure_ascii=False))
    process = subprocess.run([sys.executable, '-m', 'app.base_models.generate_process', str(run_directory / 'request.json')],
                             cwd=BACKEND, env={'PATH': '/usr/bin:/bin', 'HF_HUB_OFFLINE': '1', 'PYTHONPATH': str(BACKEND)},
                             capture_output=True, text=True, timeout=300)
    assert process.returncode == 0, process.stdout
    outputs = [json.loads(line) for line in (run_directory / 'outputs.jsonl').read_text().splitlines()]
    assert [o['id'] for o in outputs] == ['i0', 'i1'] and all(0 < o['outputTokens'] <= 4 for o in outputs)
    summary = json.loads((run_directory / 'summary.json').read_text())
    assert summary['decoding']['do_sample'] is False and summary['tokensPerBanglaChar'] > 0
