"""Reload a LoRA checkpoint in a fresh process and compare logits with training (Step 15 Phase E).

Runs only in the training runtime: python -m app.sft.reload_process <base-model-folder> <checkpoint-folder>
Prints one JSON line. The checkpoint's probe.safetensors holds the input and the
logits the training process computed when it saved the checkpoint.
"""
import json
import sys

# bf16 keeps 8 significant bits, so recomputation may differ by a few rounding steps
# relative to the logit scale (one step is 0.125 for logits near 30).
RELATIVE_TOLERANCE = 0.02


def main(base, checkpoint):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    probe = load_file(f'{checkpoint}/probe.safetensors')
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                                                 dtype=torch.bfloat16, use_safetensors=True).to(device)
    model = PeftModel.from_pretrained(model, checkpoint, is_trainable=False).to(device)
    model.eval()
    with torch.no_grad():
        logits = model(input_ids=probe['input_ids'].to(device)).logits[0, probe['positions'].to(device)].float().cpu()
    expected = probe['logits']
    difference = float((logits - expected).abs().max())
    tolerance = RELATIVE_TOLERANCE * max(1.0, float(expected.abs().max()))
    # The predicted token must match, unless the expected top two are closer than the tolerance (a near tie).
    top = expected.topk(2, dim=-1).values
    clear = (top[:, 0] - top[:, 1]) > tolerance
    matches = bool(torch.equal(logits.argmax(-1)[clear], expected.argmax(-1)[clear]))
    return {'device': device, 'maxAbsDifference': round(difference, 6), 'argmaxMatches': matches,
            'tolerance': round(tolerance, 6), 'passed': matches and difference <= tolerance}


if __name__ == '__main__':
    try:
        print(json.dumps(main(sys.argv[1], sys.argv[2])))
    except Exception as exc:
        print(json.dumps({'error': type(exc).__name__ + ': ' + str(exc)[:300]}))
        sys.exit(1)
