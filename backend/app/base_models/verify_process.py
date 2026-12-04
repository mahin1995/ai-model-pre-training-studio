"""Offline load check for an imported base model. Runs only in the training runtime.

Usage: python -m app.base_models.verify_process <model-directory>
Prints one JSON line. Never downloads anything and never trusts remote code.
"""
import importlib.metadata
import json
import platform
import sys
import time


def main(directory):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    messages = [{'role': 'user', 'content': 'Reply with one short greeting.'}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    cuda = torch.cuda.is_available()
    device = 'cuda' if cuda else 'cpu'
    model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                                 dtype=torch.bfloat16, use_safetensors=True).to(device)
    model.eval()
    encoded = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)
    ids = {key: encoded[key].to(device) for key in ('input_ids', 'attention_mask')}
    with torch.no_grad():
        logits = model(**ids).logits
        if not torch.isfinite(logits).all():
            raise ValueError('The model produced nonfinite logits.')
        output = model.generate(**ids, max_new_tokens=8, do_sample=False)
    generated = output[0, ids['input_ids'].shape[1]:]
    result = {'loaded': True, 'device': device, 'deviceName': torch.cuda.get_device_name(0) if cuda else 'CPU',
              'dtype': 'bfloat16', 'parameters': sum(p.numel() for p in model.parameters()),
              'promptTokens': int(ids['input_ids'].shape[1]), 'generatedTokens': int(generated.shape[0]),
              'sample': tokenizer.decode(generated, skip_special_tokens=True)[:200],
              'peakCudaBytes': torch.cuda.max_memory_allocated() if cuda else None,
              'seconds': round(time.monotonic() - started, 2),
              'versions': {**{n: importlib.metadata.version(n) for n in ('torch', 'transformers', 'tokenizers', 'safetensors')},
                           'python': platform.python_version()}}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception as exc:  # Report a bounded reason; the caller decides.
        print(json.dumps({'loaded': False, 'error': type(exc).__name__ + ': ' + str(exc)[:300]}))
        sys.exit(1)
