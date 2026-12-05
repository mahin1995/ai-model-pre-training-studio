"""Greedy chat generation for a fixed prompt set. Runs only in the training runtime.

Usage: python -m app.base_models.generate_process <request.json>
The request names a verified model directory, chat messages per item and decoding
settings. Outputs are appended to <run>/outputs.jsonl as they finish; a summary
is written to <run>/summary.json. Nothing is downloaded.

With adapterDirectory, a LoRA adapter (Step 15 Phase E) is applied to the base.
With regressionPassages, the summary also reports bits per character on general
Bangla text, so fine-tuned adapters can be checked for forgetting.
"""
import math
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import sys
import time

THINK = re.compile(r'<think>.*?</think>\s*', re.DOTALL)


def main(request_path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    request = json.loads(Path(request_path).read_text(encoding='utf-8'))
    run = Path(request['runDirectory'])
    directory = request['modelDirectory']
    maximum = request['maxNewTokens']
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    started = time.monotonic()
    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                                 dtype=torch.bfloat16, use_safetensors=True).to(device)
    if request.get('adapterDirectory'):
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, request['adapterDirectory'], is_trainable=False).to(device)
    model.eval()
    load_seconds = time.monotonic() - started
    stop = tokenizer.eos_token_id
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop
    decoding = {'max_new_tokens': maximum, 'do_sample': False, 'temperature': None, 'top_p': None, 'top_k': None,
                'repetition_penalty': 1.0, 'pad_token_id': pad}
    total_tokens = total_seconds = 0
    with (run / 'outputs.jsonl').open('w', encoding='utf-8') as outputs:
        for item in request['items']:
            prompt = tokenizer.apply_chat_template(item['messages'], tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
            encoded = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)
            inputs = {key: encoded[key].to(device) for key in ('input_ids', 'attention_mask')}
            if device == 'cuda':
                torch.cuda.synchronize()
            tick = time.monotonic()
            with torch.no_grad():
                generated = model.generate(**inputs, **decoding)[0, inputs['input_ids'].shape[1]:]
            if device == 'cuda':
                torch.cuda.synchronize()
            seconds = time.monotonic() - tick
            ids = generated.tolist()
            ended = bool(ids) and ids[-1] in ({stop} | set(model.generation_config.eos_token_id
                                                            if isinstance(model.generation_config.eos_token_id, list)
                                                            else [model.generation_config.eos_token_id]))
            raw = tokenizer.decode(ids, skip_special_tokens=True)
            text = THINK.sub('', raw).strip()
            total_tokens += len(ids)
            total_seconds += seconds
            outputs.write(json.dumps({'id': item['id'], 'output': text, 'removedThinking': text != raw.strip(),
                                      'promptTokens': int(inputs['input_ids'].shape[1]), 'outputTokens': len(ids),
                                      'endedWithEos': ended, 'hitLimit': len(ids) >= maximum and not ended,
                                      'seconds': round(seconds, 3)}, ensure_ascii=False) + '\n')
            outputs.flush()
    bangla = [text for text in request.get('banglaSamples', []) if text]
    english = [text for text in request.get('englishSamples', []) if text]

    def per_char(texts):
        characters = sum(len(t) for t in texts)
        return round(sum(len(tokenizer(t, add_special_tokens=False)['input_ids']) for t in texts) / characters, 4) if characters else None

    regression = None
    if passages := request.get('regressionPassages'):
        nats = characters = 0.0
        for passage in passages:
            ids = tokenizer(passage, return_tensors='pt', add_special_tokens=False)['input_ids'].to(device)
            if ids.shape[1] < 2:
                continue
            with torch.no_grad():
                loss = model(input_ids=ids, labels=ids).loss.float().item()
            nats += loss * (ids.shape[1] - 1)
            # Characters predicted: everything after the first token.
            characters += len(passage) - len(tokenizer.decode(ids[0, :1]))
        regression = round(nats / math.log(2) / characters, 4) if characters else None

    summary = {'device': device, 'generalBanglaBitsPerChar': regression, 'deviceName': torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU',
               'parameters': sum(p.numel() for p in model.parameters()), 'loadSeconds': round(load_seconds, 2),
               'generationSeconds': round(total_seconds, 2), 'generatedTokens': total_tokens,
               'tokensPerSecond': round(total_tokens / total_seconds, 1) if total_seconds else None,
               'peakCudaBytes': torch.cuda.max_memory_allocated() if device == 'cuda' else None,
               'tokensPerBanglaChar': per_char(bangla), 'tokensPerEnglishChar': per_char(english),
               'decoding': {k: v for k, v in decoding.items() if k != 'pad_token_id'},
               'versions': {**{n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'tokenizers')},
                            'python': platform.python_version()}}
    (run / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception as exc:
        print(json.dumps({'error': type(exc).__name__ + ': ' + str(exc)[:300]}))
        sys.exit(1)
