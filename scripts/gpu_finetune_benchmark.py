#!/usr/bin/env python3
"""Measure LoRA fine-tuning memory and speed on the local GPU without downloading weights.

Run with a CUDA training interpreter, for example:

    .venv-training-cu128/bin/python scripts/gpu_finetune_benchmark.py --preset 1.5b --sequence 1024

Models are randomly initialized with the published shapes of small open models, so
memory and throughput match a real base of that size. Loss values are meaningless.
"""
import argparse
import gc
import json
import platform
import time

PRESETS = {
    # Shapes follow common small decoder-only instruction models (grouped-query attention, large vocabulary).
    '0.5b': dict(hidden_size=896, intermediate_size=4864, num_hidden_layers=24, num_attention_heads=14,
                 num_key_value_heads=2, vocab_size=151_936, tie_word_embeddings=True),
    '1.5b': dict(hidden_size=1536, intermediate_size=8960, num_hidden_layers=28, num_attention_heads=12,
                 num_key_value_heads=2, vocab_size=151_936, tie_word_embeddings=True),
    '3b': dict(hidden_size=2048, intermediate_size=11_008, num_hidden_layers=36, num_attention_heads=16,
               num_key_value_heads=2, vocab_size=151_936, tie_word_embeddings=True),
}
TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def run(preset, sequence, micro_batch, steps, rank, checkpointing):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    config = Qwen2Config(**PRESETS[preset], max_position_embeddings=max(sequence, 4096), use_cache=False,
                         attn_implementation='sdpa', torch_dtype='bfloat16')
    with torch.device('cuda'):
        model = Qwen2ForCausalLM(config).to(torch.bfloat16)
    base_parameters = sum(p.numel() for p in model.parameters())
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=rank, lora_alpha=rank * 2,
                                             lora_dropout=0.05, target_modules=TARGETS))
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=2e-4, weight_decay=0.01)
    ids = torch.randint(0, config.vocab_size, (micro_batch, sequence), device='cuda')
    model.train()
    timings = []
    for step in range(steps):
        torch.cuda.synchronize()
        started = time.perf_counter()
        loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        timings.append(time.perf_counter() - started)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite loss')
    measured = timings[1:] or timings  # The first step includes kernel selection.
    seconds = sum(measured) / len(measured)
    return {'preset': preset, 'sequence': sequence, 'microBatch': micro_batch, 'loraRank': rank,
            'gradientCheckpointing': checkpointing, 'baseParameters': base_parameters,
            'trainableParameters': sum(p.numel() for p in trainable), 'steps': steps,
            'secondsPerStep': round(seconds, 3), 'tokensPerSecond': round(micro_batch * sequence / seconds),
            'peakAllocatedGiB': round(torch.cuda.max_memory_allocated() / 1024**3, 2),
            'peakReservedGiB': round(torch.cuda.max_memory_reserved() / 1024**3, 2), 'status': 'ok'}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--preset', choices=sorted(PRESETS), action='append')
    parser.add_argument('--sequence', type=int, action='append')
    parser.add_argument('--micro-batch', type=int, default=1)
    parser.add_argument('--steps', type=int, default=6)
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--no-checkpointing', action='store_true')
    args = parser.parse_args()

    import importlib.metadata
    import torch
    if not torch.cuda.is_available():
        raise SystemExit('CUDA is not available in this interpreter. Use the cu128 training environment.')
    if not torch.cuda.is_bf16_supported():
        raise SystemExit('This GPU does not support bf16.')
    print(json.dumps({'device': torch.cuda.get_device_name(0),
                      'totalGiB': round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
                      'versions': {name: importlib.metadata.version(name) for name in
                                   ('torch', 'transformers', 'peft', 'accelerate')},
                      'cudaRuntime': torch.version.cuda, 'python': platform.python_version()}))
    for preset in args.preset or ['0.5b', '1.5b', '3b']:
        for sequence in args.sequence or [1024, 2048]:
            try:
                result = run(preset, sequence, args.micro_batch, args.steps, args.rank, not args.no_checkpointing)
            except torch.OutOfMemoryError:
                result = {'preset': preset, 'sequence': sequence, 'microBatch': args.micro_batch, 'status': 'out-of-memory'}
            gc.collect()
            torch.cuda.empty_cache()
            print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
