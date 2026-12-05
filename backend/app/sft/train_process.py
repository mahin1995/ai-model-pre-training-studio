"""LoRA fine-tuning of an imported base model on a published Q&A dataset version (Step 15 Phase E).

Runs only in the training runtime: python -m app.sft.train_process <request.json>

The request names verified folders (base model, dataset version, run folder), the
validated configuration and, optionally, a checkpoint to resume or an adapter to
start from. Progress is appended to <run>/metrics.jsonl as one JSON event per line.
Checkpoints are written to <run>/checkpoints/.tmp-step-N and renamed to step-N
when complete; the executor hashes and publishes them. If <run>/stop.request
appears, a checkpoint is saved after the current optimizer step and the process
exits cleanly, so cancelling loses no finished work.

Loss is assistant-only (chat_format.encode) and token-weighted across the whole
effective batch. Nothing is downloaded and no remote code is run.
"""
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import shutil
import sys
import time

from .chat_format import IGNORE, FormatError, encode, pad

PROBE_FILE = 'probe.safetensors'
STATE_FILE = 'training_state.pt'


def read_jsonl(path):
    with open(path, encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


class Events:
    def __init__(self, path):
        self.stream = open(path, 'a', encoding='utf-8')

    def __call__(self, kind, **values):
        self.stream.write(json.dumps({'type': kind, 'time': round(time.time(), 3), **values}, ensure_ascii=False) + '\n')
        self.stream.flush()


def encode_split(tokenizer, records, maximum, split):
    encoded, rejected = [], []
    for record in records:
        try:
            encoded.append(encode(tokenizer, record['messages'], maximum))
        except FormatError as exc:
            rejected.append(f"{record.get('id', '?')}: {exc}")
    if rejected:
        raise FormatError(f'{len(rejected)} {split} example(s) cannot be used. First: {rejected[0]} '
                          'Raise the sequence length or shorten those examples.')
    return encoded


def schedule(total, warmup):
    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return factor


def collate(torch, items, pad_id, device):
    length = max(len(item['input_ids']) for item in items)
    padded = [pad(item, length, pad_id) for item in items]
    return {key: torch.tensor([p[key] for p in padded], dtype=torch.long, device=device)
            for key in ('input_ids', 'labels', 'attention_mask')}


def main(request_path):
    import torch
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    request = json.loads(Path(request_path).read_text(encoding='utf-8'))
    config = request['config']
    run = Path(request['runDirectory'])
    checkpoints = run / 'checkpoints'
    checkpoints.mkdir(exist_ok=True)
    stop_file = run / 'stop.request'
    emit = Events(run / 'metrics.jsonl')
    seed = config['seed']
    random.seed(seed)
    torch.manual_seed(seed)
    device = 'cuda' if request.get('device', 'auto') != 'cpu' and torch.cuda.is_available() else 'cpu'
    if request.get('device') == 'cuda' and device != 'cuda':
        raise RuntimeError('CUDA was requested but is not available in the training runtime.')

    tokenizer = AutoTokenizer.from_pretrained(request['modelDirectory'], local_files_only=True, trust_remote_code=False)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    dataset = Path(request['datasetDirectory'])
    train_records = read_jsonl(dataset / 'train.jsonl')
    validation_records = read_jsonl(dataset / 'validation.jsonl')
    train = encode_split(tokenizer, train_records, config['maxSequence'], 'training')
    validation = encode_split(tokenizer, validation_records, config['maxSequence'], 'validation')
    if not train or not validation:
        raise FormatError('The dataset version needs training and validation examples.')

    model = AutoModelForCausalLM.from_pretrained(request['modelDirectory'], local_files_only=True, trust_remote_code=False,
                                                 dtype=torch.bfloat16, use_safetensors=True).to(device)
    model.config.use_cache = False
    if config['gradientCheckpointing']:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=config['loraRank'], lora_alpha=config['loraAlpha'],
                                             lora_dropout=config['loraDropout'], target_modules='all-linear'))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config['learningRate'], weight_decay=config['weightDecay'])
    effective, micro = config['effectiveBatch'], config['microBatch']
    steps_per_epoch = math.ceil(len(train) / effective)
    total = steps_per_epoch * config['epochs']
    warmup = max(1, round(total * config['warmupRatio'])) if config['warmupRatio'] > 0 else 0
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule(total, warmup))

    def load_adapter(folder):
        result = set_peft_model_state_dict(model, load_file(str(Path(folder) / 'adapter_model.safetensors'), device=device))
        missing = [key for key in result.missing_keys if 'lora_' in key]
        if result.unexpected_keys or missing:
            raise RuntimeError('The adapter does not match this base model and LoRA configuration.')

    step = 0
    if resume := request.get('resume'):
        load_adapter(resume['folder'])
        state = torch.load(Path(resume['folder']) / STATE_FILE, map_location=device, weights_only=True)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        step = state['step']
        random.setstate((state['rng']['pythonVersion'], tuple(state['rng']['python']), None))
        torch.set_rng_state(state['rng']['torch'].cpu())
        if device == 'cuda' and state['rng'].get('cuda') is not None:
            torch.cuda.set_rng_state(state['rng']['cuda'].cpu())
    elif request.get('initAdapter'):
        load_adapter(request['initAdapter'])

    emit('start', step=step, totalSteps=total, stepsPerEpoch=steps_per_epoch, warmupSteps=warmup,
         trainExamples=len(train), validationExamples=len(validation),
         trainSupervisedTokens=sum(e['supervisedTokens'] for e in train),
         longestExample=max(e['totalTokens'] for e in train + validation), device=device,
         deviceName=torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU',
         parameters=sum(p.numel() for p in model.parameters()), trainableParameters=sum(p.numel() for p in trainable),
         resumed=bool(resume), versions={**{n: importlib.metadata.version(n) for n in
                                            ('torch', 'transformers', 'peft', 'tokenizers', 'safetensors')},
                                         'python': platform.python_version()})

    def order(epoch):
        return torch.randperm(len(train), generator=torch.Generator().manual_seed(seed * 1000 + epoch)).tolist()

    def validation_loss():
        model.eval()
        loss_sum = tokens = 0.0
        with torch.no_grad():
            for start in range(0, len(validation), micro):
                chunk = validation[start:start + micro]
                batch = collate(torch, chunk, pad_id, device)
                # num_items_in_batch=1 makes the model return the summed token loss.
                loss_sum += model(**batch, num_items_in_batch=1).loss.float().item()
                tokens += sum(e['supervisedTokens'] for e in chunk)
        model.train()
        return loss_sum / tokens

    def samples():
        model.eval()
        found = []
        for record in validation_records[:config['samplePrompts']]:
            prompt = tokenizer.apply_chat_template(record['messages'][:-1], tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False)
            encoded = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)
            inputs = {key: encoded[key].to(device) for key in ('input_ids', 'attention_mask')}
            with torch.no_grad():
                generated = model.generate(**inputs, max_new_tokens=config['sampleMaxTokens'], do_sample=False,
                                           temperature=None, top_p=None, top_k=None, pad_token_id=pad_id, use_cache=True)
            text = tokenizer.decode(generated[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()
            found.append({'id': record.get('id'), 'question': record.get('question'), 'expected': record['messages'][-1]['content'],
                          'output': text})
        model.train()
        return found

    def probe():
        """Logits on the first validation example, compared after reloading the adapter in a fresh process."""
        model.eval()
        example = validation[0]
        ids = torch.tensor([example['input_ids']], dtype=torch.long, device=device)
        positions = torch.tensor([example['promptTokens'] - 1, len(example['input_ids']) - 1], dtype=torch.long)
        with torch.no_grad():
            logits = model(input_ids=ids).logits[0, positions.to(device)].float().cpu()
        model.train()
        return {'input_ids': ids.cpu(), 'positions': positions, 'logits': logits.contiguous()}

    def save(epoch, train_loss, val_loss):
        folder = checkpoints / f'.tmp-step-{step:06d}'
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        model.save_pretrained(str(folder))
        (folder / 'README.md').unlink(missing_ok=True)  # PEFT's generated model card; the run report replaces it.
        rng = {'python': list(random.getstate()[1]), 'pythonVersion': random.getstate()[0], 'torch': torch.get_rng_state(),
               'cuda': torch.cuda.get_rng_state() if device == 'cuda' else None}
        torch.save({'step': step, 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'rng': rng},
                   folder / STATE_FILE)
        save_file(probe(), str(folder / PROBE_FILE))
        (folder / 'trainer.json').write_text(json.dumps({'step': step, 'epoch': epoch, 'trainLoss': train_loss,
                                                         'validationLoss': val_loss, 'totalSteps': total}, indent=2) + '\n')
        final = checkpoints / f'step-{step:06d}'
        shutil.rmtree(final, ignore_errors=True)
        folder.rename(final)
        saved['step'] = step
        emit('checkpoint', step=step, epoch=epoch, trainLoss=train_loss, validationLoss=val_loss, folder=final.name)

    model.train()
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    train_loss = None
    saved = {'step': step}
    while step < total:
        if stop_file.exists():
            if step > saved['step']:  # Nothing new to save if no step finished since the last checkpoint.
                save(round(step / steps_per_epoch, 4), train_loss, None)
            emit('stopped', step=step)
            return
        epoch, within = divmod(step, steps_per_epoch)
        indices = order(epoch)[within * effective:(within + 1) * effective]
        batch_items = [train[i] for i in indices]
        supervised = sum(item['supervisedTokens'] for item in batch_items)
        started = time.monotonic()
        loss_sum = 0.0
        for start in range(0, len(batch_items), micro):
            batch = collate(torch, batch_items[start:start + micro], pad_id, device)
            loss = model(**batch, num_items_in_batch=supervised).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f'The loss became non-finite at step {step + 1}. Lower the learning rate.')
            loss.backward()
            loss_sum += loss.float().item()
        norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        rate = scheduler.get_last_lr()[0]
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        if device == 'cuda':
            torch.cuda.synchronize()
        step += 1
        train_loss = round(loss_sum, 6)
        seconds = time.monotonic() - started
        tokens = sum(len(item['input_ids']) for item in batch_items)
        emit('train', step=step, epoch=round(step / steps_per_epoch, 4), loss=train_loss, learningRate=rate,
             gradNorm=round(float(norm), 4), tokens=tokens, supervisedTokens=supervised, seconds=round(seconds, 3),
             peakCudaBytes=torch.cuda.max_memory_allocated() if device == 'cuda' else None)
        if step % config['evalEvery'] == 0 or step == total or step % steps_per_epoch == 0:
            value = round(validation_loss(), 6)
            emit('eval', step=step, epoch=round(step / steps_per_epoch, 4), validationLoss=value, samples=samples())
            save(round(step / steps_per_epoch, 4), train_loss, value)
    emit('done', step=step)


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception as exc:  # The executor shows the last line to the user.
        name = type(exc).__name__
        message = str(exc)[:400]
        if 'out of memory' in message.lower():
            message = 'The GPU ran out of memory. Lower the micro-batch or sequence length, or keep gradient checkpointing on.'
        print(json.dumps({'error': message if name in ('FormatError', 'RuntimeError') or 'GPU' in message else f'{name}: {message}'}))
        sys.exit(1)
