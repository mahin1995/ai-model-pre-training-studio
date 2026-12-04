# Step 15 Phase A — GPU runtime verification

Date: 2026-12-04. Machine: local workstation, NVIDIA GeForce RTX 3060 (12 GiB, 11.63 GiB visible to Torch), driver 595.99.02, Python 3.14.4.

## What changed

- **Separate CUDA runtime.** `.venv-training-cu128` holds Torch 2.11.0+cu128 (CUDA runtime 12.8), Transformers 4.57.6, PEFT 0.22.0 and Accelerate 1.16.0, using 6.9 GiB of disk. The existing CPU runtime `.venv-training` (Torch 2.11.0+cpu) is unchanged. A separate environment is needed because checkpoint resume and inference require the exact Torch version string a checkpoint was trained with, and `2.11.0+cu128` differs from `2.11.0+cpu`. Replacing the CPU runtime in place would make every existing checkpoint unloadable.
- **`scripts/setup_training.py`** has two new options. `--environment` selects a `.venv-training*` directory inside the repository; the default is still `.venv-training`. `--finetune` also installs `backend/requirements-finetune.txt`. `studio-runtime.json` now records whether `--finetune` was used.
- **`backend/requirements-finetune.txt`** pins `peft==0.22.0` and `accelerate==1.16.0`. Resolving them changed no package pinned in `requirements-training.txt`.
- **`scripts/gpu_finetune_benchmark.py`** measures LoRA memory and throughput using randomly initialized models with the shapes of small open instruction models. It downloads no weights.
- **`.gitignore`** ignores `.venv-training-*/`.

Command used:

```bash
python3 scripts/setup_training.py --profile cu128 --environment .venv-training-cu128 --python /usr/bin/python3.14 --finetune
```

The first install took about 25 minutes at 4–6 MB/s. The earlier timeout was most likely caused by the size of the download: about 3 GiB of CUDA wheels.

## Tests

| Check | Runtime | Result |
| --- | --- | --- |
| Runtime probe (`app.training.probe`) | cu128 | CPU and CUDA forward/backward passed on the RTX 3060 |
| Numerical suite (`backend/training_tests`) | cu128 | 15 passed |
| `test_smoke_training_api.py`, including `test_real_cuda_smoke_when_runtime_supports_it` | cu128 via `STUDIO_TRAINING_PYTHON` | 2 passed, 0 skipped. A real CUDA training job ran through the API with reload verified |
| Full backend suite | cu128 via `STUDIO_TRAINING_PYTHON` | **100 passed, 0 skipped** (3m58s) |
| Full backend suite (before this change) | cpu | 99 passed, 1 skipped (CUDA) |

## LoRA benchmark

LoRA rank 16 on attention and MLP projections, bf16 weights, gradient checkpointing, micro-batch 1, AdamW on adapter parameters, and a 151,936-token vocabulary. Each configuration ran 6 steps, and the first step was excluded from timing. Other applications were using 0.6–1.9 GiB of VRAM during the run.

| Model shape | Base parameters | Sequence | Seconds/step | Tokens/s | Peak allocated | Peak reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5B | 494M | 1,024 | 0.38 | 2,675 | 2.83 GiB | 4.36 GiB |
| 0.5B | 494M | 2,048 | 0.78 | 2,611 | 4.62 GiB | 6.69 GiB |
| 1.5B | 1,544M | 1,024 | 0.93 | 1,098 | 6.64 GiB | 8.31 GiB |
| 1.5B | 1,544M | 2,048 | 2.05 | 999 | 6.76 GiB | 9.20 GiB |
| 3B | ~3.1B | 1,024 | — | — | out of memory | — |
| 3B | ~3.1B | 2,048 | — | — | out of memory | — |

What this means for Phase C:

- **bf16 LoRA fits up to about 1.5B parameters** on this GPU. At 2,048 tokens the 1.5B shape reserves 9.2 GiB, so close other GPU applications during training.
- **3B bases need QLoRA** (4-bit base with `bitsandbytes`), which is not installed yet. Add it only if the Phase C bake-off shows a 3B candidate is clearly better.
- **The time budget is small.** For example, 800 examples × ~700 tokens × 3 epochs is about 1.7M tokens, which takes roughly 26 minutes at about 1,100 tokens/s on a 1.5B base.
- Models with a larger vocabulary, such as about 262k tokens, use more memory for logits than these measurements show. Re-measure a chosen base with its real configuration.

## Determinism policy for GPU fine-tuning

- The existing scratch pilot path is unchanged: it keeps `use_deterministic_algorithms` and its exact reload and resume checks. Its CUDA test passed with `reloadMatches`.
- The new LoRA path (Phase E) will record seeds and runtime versions, but will accept resume and reload that **match within a recorded tolerance** rather than bit-exactly. Deterministic CUDA kernels slow training down, and LoRA results are judged by evaluation rather than exact replay.

## How to switch the Studio to the CUDA runtime

Add this to `.env`, then restart the API:

```bash
STUDIO_TRAINING_PYTHON=/home/mahin/Downloads/code/ai/pre-training-studio/.venv-training-cu128/bin/python
```

While this is set, checkpoints trained with the CPU runtime cannot be resumed or evaluated, because of the exact-version check. Remove the line to switch back. The `.env` file was not changed during this verification.
