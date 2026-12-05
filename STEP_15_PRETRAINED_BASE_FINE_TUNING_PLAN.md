# Step 15 — Fine-tune a pretrained open-weight base

Status: planned (2026-12-04). Replaces "Studio scratch checkpoint" as the parent for [Step 13 SFT](STEP_13_SUPERVISED_FINE_TUNING_PLAN.md) for the aviation Q&A use case in [the use-case plan](MID_TRAINING_FINE_TUNING_PLAN.md). The scratch pre-training path stays in the Studio unchanged; this step adds a second route beside it.

## Why the route changes

The scratch base cannot carry SFT. The [Step 9 pilot](artifacts/STEP_9_PILOT_RESULT.md) produced whitespace-only output on 11 of 12 prompts after 70 updates on seven blocks, with external perplexity around 860. SFT teaches format and behavior; it cannot supply the general Bangla language ability the base lacks. Reaching that ability from scratch needs far more data and GPU time than this project has.

A small open-weight instruction model already reads and writes Bangla and English. Fine-tuning it with LoRA on reviewed aviation Q&A examples is achievable on the local RTX 3060 (12 GiB) and reuses most of the Studio: datasets, review, versioning, the job queue, Evaluation and Playground.

## Current constraints in the code

| Area | Today | Needed |
| --- | --- | --- |
| Training runtime | `.venv-training` has Torch 2.11.0 **CPU**; CUDA never verified | `cu128` profile, verified on the 3060, plus pinned `peft`, `accelerate` (and `bitsandbytes` only if QLoRA is chosen) |
| Model class | `GPT2LMHeadModel` hard-coded in `training/core.py`, `inference/core.py`, `training/verify_process.py` | `AutoModelForCausalLM` + optional PEFT adapter, only on the new path |
| Tokenizer | Studio BPE via `tokenizers.Tokenizer.from_file`, fixed special-token IDs | The base model's own tokenizer and chat template, frozen with the base |
| Model source | Only Studio checkpoints; training child runs with `HF_HUB_OFFLINE=1` | Explicit, one-time base-model import with pinned revision and file hashes. The child stays offline |
| SFT format | `source-qa-v1` plain prompt with `[BOS]`/`[EOS]` IDs (`tokenizers/sft.py`) | `source-qa-chat-v1`: the same Source/Question content inside the base model's chat template, assistant-only loss |
| Optimizer | Batch 1, constant LR, no weight decay, fp32 | Micro-batch + gradient accumulation, warmup + cosine, weight decay, bf16, gradient checkpointing |
| Run limits | 1 GiB checkpoints, 2,048 blocks, 10k steps | Adapter checkpoints are tens of MB, so the 1 GiB limit fits; block/step limits for this profile are set by example count × epochs |

## Phase A — GPU runtime (blocker)

1. Run `python3 scripts/setup_training.py --profile cu128` and fix the timeout seen earlier (pre-download the wheel to a wheelhouse if needed).
2. Add pinned `peft` and `accelerate` to a fine-tuning requirements set. Add `bitsandbytes` only if Phase C selects a base above ~2B parameters.
3. Run the numerical suite on CUDA, including the currently skipped CUDA test. Run one bf16 forward/backward pass on a 1B-class model and record peak VRAM and tokens/second.
4. Decide the GPU determinism policy: keep `use_deterministic_algorithms` for fixtures, but accept "matches within recorded tolerance" for GPU resume instead of bit-exact.

**Exit:** Environment screen and Training runtime panel show CUDA ready on the 3060. CUDA numerical tests pass with no skips.

**Status: complete (2026-12-04).** The CUDA runtime is installed separately in `.venv-training-cu128`, so CPU checkpoints stay loadable. The full backend suite passes with 100 tests and no skips. bf16 LoRA fits a 1.5B base at up to 2,048 tokens; a 3B base runs out of memory and needs QLoRA. See [Phase A verification](artifacts/STEP_15_PHASE_A_VERIFICATION.md).

## Phase B — Base-model import

1. Migration `010_base_models.sql`: `base_models` with source repo, pinned commit revision, license name and note, parameter count, tokenizer and chat-template hash, per-file SHA-256 manifest, storage key, and import status.
2. Import through an explicit action (script first, UI button later). Only this step uses the network: download a pinned revision into `STUDIO_DATA_DIR/base-models/<id>/`, hash every file, and record the license. Reject unpinned revisions. Training and inference stay offline and verify hashes before load.
3. The user confirms the license, the same way dataset permission is confirmed today. A base cannot be used for training until it is confirmed.
4. Model Config gets a **Base** selector with two options: *Studio checkpoint* (existing path) or *Imported pretrained model* (new).

**Exit:** One imported base reloads offline from the training runtime with verified hashes. Tests cover a tampered file, an unpinned revision, an unconfirmed license and cross-project access.

**Status: code complete (2026-12-04).** What was built:

- Migration `010_base_models.sql`, `backend/app/base_models/` (store, router, `verify_process`), `scripts/import_base_model.py`, and a **Base models** panel on the Model Config screen. The panel lists models, re-checks files and confirms licenses.
- **Base models are workspace-level, not per project.** Each one is several GiB and this is a single-user workspace, so the cross-project test is replaced by checks at the point of use. Fine-tuning runs (Phase E) are workspace-level too, and a base cannot be deleted while a run uses it.
- **The import accepts safetensors weights and tokenizer/config files only.** Pickle weights, remote code, links, folders and unsupported architectures are rejected. Imports must be pinned to a full commit hash.
- **Downloads use HTTPS with byte-range resume.** The library downloader stalled (Xet) and could not resume. Each file is checked against the hash Hugging Face publishes for it, and `--from-directory` accepts files downloaded elsewhere.
- **The load check runs offline in the training runtime**, in bf16 on CUDA when available, and includes a short generation.
- **Tests:** 25 store/API tests, 3 training-runtime tests on a tiny local model, and 3 frontend service tests.
- **Gated models (Gemma, Llama) are supported with an optional token (2026-12-05).**
  - Put a Hugging Face read token in `.env` as `HF_TOKEN`; the page shows which account it belongs to.
  - The token goes only to huggingface.co, and httpx drops it when a download redirects to the file CDN. It is never written to the database, logs or packages.
  - Look-up checks access per model. Without a token, or before the license is accepted on the model page, it explains what to do instead of failing mid-download.
- **Browse Hugging Face on the page:** a live search of text-generation models with filters for size, sort order and the Bengali tag. Each result shows parameters, architecture, license and whether it can be imported.
- **Suggestions,** all checked to fit LoRA in bf16:

  | Access | Models |
  | --- | --- |
  | Public | Qwen3-0.6B, Qwen2.5-0.5B-Instruct, Qwen2.5-1.5B-Instruct, Qwen3-1.7B |
  | Gated | google/gemma-3-1b-it, meta-llama/Llama-3.2-1B-Instruct, google/gemma-2-2b-it (4.9 GiB) |
- **Everything runs from the Fine-tuning page (2026-12-04), with no terminal needed.**
  - **Import:** look up a model to see its latest commit, license, size and supported status, then import that commit. Jobs live in `base_model_jobs` (migration `011`), and downloads run on their own worker so they never block GPU jobs.
  - **Progress:** the page shows the file, MiB done, speed and time left.
  - **Failure and cancel:** a dropped connection retries with resume. A failed import keeps its partial files, so Retry continues where it stopped; Cancel deletes them.
  - **Shared code:** the logic lives in `backend/app/base_models/importer.py`, and the scripts are now thin wrappers.
  - **Load check:** uses `STUDIO_FINETUNE_PYTHON`, otherwise `.venv-training-cu128` if present, otherwise the training runtime.

## Phase C — Baseline bake-off (decide before training anything)

1. Shortlist 2–3 small instruction models that officially or demonstrably handle Bengali and fit 12 GiB for LoRA. Example families to check: Qwen (Apache-2.0 variants), Gemma (Gemma terms, broad multilingual coverage), Llama 3.x (community license, Bengali not officially listed). Use the newest available release and recheck each license when starting; record why each was shortlisted.
2. Build a frozen **development prompt set** of 40–60 items from validation source families. Each item has a reviewed excerpt and question, and roughly 20% have insufficient evidence. Do not use final-test families.
3. Run each candidate zero-shot with its own chat template, fixed greedy decoding and the same excerpts. Score answer correctness, clause support, insufficient-evidence handling, Bangla quality and repetition. Record Bangla tokens per character, because it decides how much excerpt fits in the context window.
4. Choose one base. **If the best zero-shot result already meets the agreed thresholds, stop here**: an excerpt-in-prompt (retrieval) setup without fine-tuning is the cheaper product. Fine-tuning must beat this baseline to be accepted.

**Exit:** A saved Evaluation comparison of the candidates, the chosen base with its rationale, and pass thresholds written down before any SFT run.

**Setup (2026-12-04):**

- **Use:** personal study (confirmed by the project owner), so Apache-2.0 models fit.
- **Shortlist,** all ungated, Apache-2.0 and loadable by Transformers 4.57.6:

  | Model | Commit | Role |
  | --- | --- | --- |
  | Qwen/Qwen3-1.7B | `70d244cc86cc` | Main candidate |
  | Qwen/Qwen2.5-1.5B-Instruct | `989aa7980e4c` | Fits bf16 LoRA, measured in Phase A |
  | Qwen/Qwen3-0.6B | `c1899de289a0` | Small and fast |
  | Qwen/Qwen3-4B-Instruct-2507 | `cdbee75f17c0` | Optional reference ceiling; fine-tuning it needs QLoRA |

  Excluded: Gemma 3 1B and Llama 3.2 (gated), SmolLM2 (English only), and Gemma 4 "E2B-assistant" (a 78M draft model, not a standalone base).
- **Proposed family split** (owner to confirm before Phase D):

  | Role | Families |
  | --- | --- |
  | Development and SFT validation | OM-A 7.5 (Flight Time Specification Scheme), OM-A 4.4 (Scheduling of Inexperienced Flight Crew), OM-D 1.4 (Duties and Responsibilities) |
  | Reserved final test | PPC Rule.pdf together with OM-D 3.8 and the matching parts of the Training Summary. These were not opened while building the set |
  | SFT training | All other sections |

- **Prompt set:** `aviation-dev-v1` has 58 items: 46 answerable and 12 insufficient-evidence (21%). Questions are in Bangla or Bangla-English; the excerpts are cut verbatim from `doc/` by heading markers. Claude drafted the items, and they await the owner's review. The set and its builder live in `data/prompt-sets/` because they contain manual text, so they are not in git.
- **Answer contract** (also the SFT target in Phase D): answer in Bangla from the excerpt only, keep conditions, and end with `(Clause: <number>)`. When the excerpt has no answer, reply exactly `প্রদত্ত অংশে এই প্রশ্নের উত্তর নেই।`
- **Runner:** started from **Run a bake-off** on the Fine-tuning page; `scripts/bakeoff.py` is the terminal equivalent. Choose the prompt set (`data/prompt-sets/*.json`), the confirmed models and the token limit, and either start a new run or add models to the selected one. The job runs in the main GPU queue, reports answers done per model, and can be cancelled. The runner uses greedy decoding with at most 384 new tokens, disables Qwen3's thinking mode, and runs offline in the CUDA runtime. Each base is re-hashed and its license checked before loading. Results, a review sheet and a report go to `data/assessments/bakeoff/`.
- **Automatic screens:** fact-pattern recall (Bangla digits normalized), clause citation, false abstention, insufficient-evidence abstention, Bangla share, trigram repetition, truncation, and Bangla tokens per character. These are screens, not grades: correctness and clause support need the human review sheet.
- **Proposed thresholds for "zero-shot is good enough"** (owner to confirm):

  | Measure | Threshold |
  | --- | --- |
  | All key facts present | ≥ 85% of answerable items |
  | Clause cited | ≥ 90% |
  | Correct abstention | ≥ 90% |
  | False abstention | ≤ 5% |
  | Bangla-majority answers | ≥ 95% |
  | Human-reviewed answers correct | ≥ 90% |
  | Wrong or unsupported citations among reviewed answers | Zero |

  If the best base meets every threshold, skip fine-tuning and use excerpt-in-prompt. Otherwise, fine-tune the best base that fits LoRA.

## Phase D — SFT dataset

1. Reuse the existing versioned dataset, Review & Correct, permission and split workflow. One JSONL record per example: `question`, `excerpt`, `answer`, `clauses`, `sourceRevision`, `kind` (`answered` | `insufficient`), and `provenance` (who drafted it and who reviewed it).
2. Target 300–800 reviewed training examples for the first pilot, plus separate validation and final-test sets. Include 15–25% insufficient-evidence examples, and mix Bangla and Bangla-English questions.
3. Split by source family. With only a few source documents (OM-D, Section 7 Flight and Duty Time, Section 4.4 Scheduling, the PPC rule), split by chapter or section, keep revised and near-duplicate text together, and keep final-test sections out of every training stage.
4. A stronger model can draft candidate examples, but each one needs domain-reviewer approval before publication. Record drafts and reviews separately.
5. Add template `source-qa-chat-v1`. Place the existing Source/Question text in the user turn, and keep the system prompt (if any) fixed and versioned. Apply the chat template with the base tokenizer. Mask every non-assistant token and padding, supervise through the end-of-turn token, and reject examples that would need truncation. Extend the `sft-preview` endpoint to show this for an imported base.

**Exit:** A published reviewed SFT dataset version, with a preview that shows role boundaries and loss masks. Tests cover masking, the first answer token, end-of-turn supervision, overlong rejection and split-family isolation.

**Status: tooling complete, first draft batch ready for review (2026-12-04).** What was built:

- **It is a dedicated workspace-level module, `backend/app/sft/`, with migration `012_sft_examples.sql`, not the project dataset pipeline.** That pipeline assigns groups to splits at random by ratio, so it cannot guarantee that the reserved final-test sections stay out of training. Here each family is assigned to a split explicitly, and an example's family comes from locating its excerpt verbatim in `doc/`; what the draft claims is ignored.
- **Source catalog:** `sources.py` parses the manuals into 97 families: OM-A 7.1–7.12, OM-A 4.4, OM-D X.Y sections, the OM-D Training Summary and PPC Rule. PDF page markers are ignored when matching. All 58 bake-off excerpts land in their expected families.
- **Split plan:** proposed on the Fine-tuning page; publishing requires the owner to confirm it.

  | Split | Families |
  | --- | --- |
  | Validation | OM-A 7.5, OM-A 4.4, OM-D 1.4 |
  | Final test | OM-D 3.8, PPC Rule |
  | Excluded | OM-D Training Summary, a derived summary that restates recurrent-training rules |
  | Train | All other families |

- **Examples:** hard checks run on import, on edit and on approval.
  - The excerpt must be verbatim and inside one family.
  - An answer ends with `(Clause: X)` and X is in the clause list; an insufficient-evidence answer is exactly the fixed reply.
  - Excluded families are refused, and duplicates are skipped.
  - Warnings flag a clause missing from both the excerpt and its label, and answers under 50% Bangla script (the bake-off's Bangla-majority screen).
- **Review:** the original draft is kept separately and never changed. Each approval, rejection or reopening records the reviewer's name and time, and any edit returns an approved example to review.
- **Publishing:** writes immutable, read-only `train/validation/test.jsonl` files with SHA-256 hashes and a manifest. Each record holds the template messages, source document hash and provenance (drafted by, reviewed by, edited or not). Publishing refuses an unconfirmed plan, a family in two splits, or the same question in two splits.
- **Template `source-qa-chat-v1`:** the same system prompt and user turn as the bake-off, byte for byte, so fine-tuned and zero-shot results compare directly.
  - `chat_format.py` (training runtime) renders it with each base's own chat template.
  - It checks that the prompt is an exact token prefix of the conversation and masks every prompt token and padding.
  - It supervises the answer through the first end-of-turn token, masks anything after it, and rejects over-long examples instead of truncating them.
  - Checked with the real Qwen3 tokenizer: the empty `<think></think>` block stays in the masked prompt, and the answer plus `<|im_end|>` are trained.
- **Token preview:** on the page, for any imported base. It shows which tokens are trained, and can check the lengths of all approved examples.
- **Draft batch 001:** `data/sft-drafts/batch-001.jsonl`, with its builder alongside; git-ignored because it contains manual text.
  - 150 drafts by Claude: 113 train (OM-A 7.1–7.4 and 7.6–7.12) and 37 validation (OM-A 7.5, 4.4, OM-D 1.4).
  - 25 are insufficient-evidence (17%). All pass the checks with no warnings.
  - No final-test family was opened.
- **Tests:** 9 API/store tests (`test_sft_dataset.py`), 3 masking tests in the training runtime (`test_sft_chat_format.py`) and 4 frontend service tests.
- **Still needed for the exit:**
  - The owner reviews the drafts and confirms the split plan.
  - More training drafts: OM-D families (1.5, 2.x, 3.x except 3.8, and so on) toward the 300–800 target.
  - Final-test examples for OM-D 3.8 and the PPC rule, ideally written by someone other than the training-set drafter.

## Phase E — LoRA fine-tuning executor

1. Add a new executor module (for example `training/finetune.py`) and leave `core.py` unchanged for scratch runs. Reuse `training/jobs.py` for the queue, heartbeats, cancellation, artifact staging, checksums and publication, with a new `objective: "sft-lora"`.
2. Starting configuration, adjustable in Model Config within validated ranges:

   | Setting | Start value |
   | --- | --- |
   | Method | LoRA, bf16 base (QLoRA 4-bit only for >2B bases) |
   | LoRA | r 16, alpha 32, dropout 0.05, attention and MLP projections |
   | Learning rate | 1e-4 to 2e-4, warmup 3–5%, cosine decay, weight decay 0.0–0.01 |
   | Batch | micro-batch 1–4, gradient accumulation to an effective 16 |
   | Sequence | Fit to the longest accepted example; 1,024–2,048 tokens |
   | Epochs | 2–3, with validation loss and a few dev prompts scored every N steps |
   | Memory | Gradient checkpointing on |

3. Checkpoints save the adapter, optimizer, scheduler and RNG state. Lineage records the base-model ID, revision and hashes, the dataset version, template version and configuration hash. Resume is supported within a run, and a new run can start from a saved adapter.
4. Select the checkpoint by validation results, never by training loss or the test set.

**Exit:** A fixture run with a tiny public-licensed model on CPU in CI-style tests. A real bounded run on the 3060 then completes, resumes after cancellation, and reloads in a fresh process with matching logits within tolerance.

**Status: code complete; the run on a real base waits for a re-import (2026-12-05).** What was built:

- **A dedicated workspace-level module, not `training/jobs.py`.** Smoke jobs are project-scoped and tied to the scratch tokenizer, sequences and a 1 GiB limit. The module follows the same patterns:
  - queue claims with `SKIP LOCKED`, heartbeats and a 120-second lease;
  - cancellation, staging-then-rename and hashed publication.
- **Where the code lives:**
  - Migration `013_finetune_runs.sql`: `finetune_runs` and `finetune_checkpoints`; only one run can be queued or running.
  - `backend/app/sft/finetune.py`: the executor; the API process never imports Torch.
  - `train_process.py` and `reload_process.py`: run in the CUDA runtime.
  - `finetune_router.py`: `/api/finetune`.
  - **LoRA fine-tuning** section on the Fine-tuning page.
  - Runs wait in the GPU worker queue, behind dataset, training, inference and bake-off jobs, and block that queue while they run.
- **Training:**
  - bf16 base with PEFT LoRA on all linear layers except the output head; gradient checkpointing.
  - AdamW with warmup and cosine decay, gradient clipping at 1.0.
  - Examples are encoded with `chat_format.encode`, the same code as the token preview. Over-long examples fail the run instead of being cut.
  - Loss covers answer tokens only and is weighted by token over the whole effective batch. A test checks it against a manual cross-entropy.
  - Defaults: rank 16, alpha 32, dropout 0.05, learning rate 2e-4, warmup 4%, micro-batch 2, effective batch 16, 1,536 tokens, 3 epochs. The API enforces the ranges.
  - Bases above 5.5 GiB of weights (about 2.5B parameters) are refused, because QLoRA (`bitsandbytes`) is not installed.
- **Validation and checkpoints:**
  - Every N steps, at each epoch end and at the last step, the run measures validation loss and greedy sample answers on a few validation prompts, then saves a checkpoint.
  - A checkpoint holds the adapter, optimizer, scheduler and RNG state, plus probe logits for the reload check. Each file is SHA-256 hashed when published.
  - Kept checkpoints: the latest two and the best. The best is chosen by validation loss only, so the test split is never read.
- **Lineage:**
  - base repo, revision and a hash of all file hashes;
  - dataset version and split hashes;
  - template version and system-prompt hash;
  - starting adapter and its hash;
  - a configuration hash.
  - It is fixed when the run is created and written to `run.json`.
- **Stop and resume:**
  - **Stop** asks the child to finish the current step and save a checkpoint (up to 5 minutes, then it is killed).
  - **Resume** re-verifies that checkpoint's hashes and continues from it, with the same data order, RNG state, optimizer and scheduler.
  - After a crash or server restart the lease expires and Resume works the same way.
  - A new run can start from any validated checkpoint trained on the same base with the same LoRA rank.
- **Reload check:** at the end, the best checkpoint is loaded in a fresh process and its logits are compared with those recorded during training. The tolerance is 2% of the logit scale, because bf16 recomputation differs by rounding steps. The predicted tokens must match. If the check fails, the run fails.
- **Verification so far:**
  - **CPU fixture**, a tiny random Qwen2 model (`backend/training_tests/test_sft_lora.py`, 5 tests):
    - the run trains and the loss falls;
    - the checkpoint layout is correct;
    - resuming from step 2 gives the same final adapter as an uninterrupted run;
    - a stop request is honoured;
    - the fresh-process reload passes;
    - the loss is token-weighted.
  - **RTX 3060, random weights with Qwen3-0.6B's real 28-layer architecture:**
    - 8 steps in 7 s at a peak of 1.07 GiB, and the loss fell from 5.18 to 3.26;
    - a run stopped mid-way and resumed gave a byte-identical final adapter;
    - the reload difference was 0.031 against a tolerance of 0.083.
  - **End to end through the API and the real worker on a throwaway database:** the run completed, older checkpoints were pruned and the reload passed. The UI screenshot was checked.
  - **Tests:** 10 executor and API tests (`backend/tests/test_finetune_api.py`) and 4 frontend service tests.
- **Still needed for the exit:**
  - Re-import a real base. Qwen3-0.6B's weights were deleted earlier; the main candidate is Qwen3-1.7B.
  - Publish a reviewed dataset version.
  - Run a bounded real fine-tune from the page, stop it once, resume it, and confirm the reload check passes.

## Phase F — Inference, evaluation and release

1. Inference and Playground load base + adapter, apply the frozen chat template, and run on the GPU when available with CPU fallback. Training still shares the single worker, so Playground waits while a run is active. Accept that for the pilot and track worker lanes as follow-up work.
2. Evaluation compares the zero-shot base and the LoRA candidates with identical prompts, excerpts and decoding. It reports the Phase C task scores plus a general-Bangla regression check.
3. After the candidate and scoring protocol are frozen, open the reserved final-test set once.
4. The release package contains the adapter, a base-model reference (repo, revision, hashes, license), the tokenizer and chat template, the dataset version, evaluation reports and known limitations. A merged full-weight export is optional and is checked against the adapter path.

**Exit:** The package restores in a clean workspace and reproduces the recorded sample outputs. The final report states whether fine-tuning beat the zero-shot baseline and by how much.

**Status: code complete; waits for a real fine-tuned adapter (2026-12-05).** Everything runs from the Fine-tuning page, in the **Evaluate and release** section and the bake-off form. What was built:

- **Where the code lives:**
  - Migration `014_evaluation_release.sql`: new GPU job kinds `ask`, `release` and `release-verify`, plus tables `final_tests` and `releases`.
  - `backend/app/sft/evaluation.py`, `release.py` and `evaluation_router.py`.
  - The bake-off runner now takes candidates.
- **Fine-tuned checkpoints join bake-offs:**
  - A checkpoint is its base plus the LoRA adapter, under the key `<repo>+lora-<run>-s<step>`.
  - It gets the same prompts, chat template, greedy decoding, automatic screens and human review screen as the zero-shot base.
  - The adapter's hashes are re-checked before loading.
- **Forgetting check:** every candidate is also scored in bits per character on `general_bangla_v1.txt`. That file has ten original general-Bangla passages on everyday topics, unrelated to the manuals, and is tracked in git. A rise against the base means the adapter forgot general Bangla.
- **Comparison:** for a candidate in a run, each measure is shown for the base and the adapter, with the change and whether it improved.
  - The verdict uses reviewed correctness when answers have been reviewed, and otherwise the automatic all-facts screen (and says so).
- **Ask a model:** one excerpt and question, put to a base or a checkpoint, using the frozen template. It runs in the GPU queue, so it waits behind training.
- **Final test:**
  - Opening it freezes the candidates (the base plus chosen checkpoints), the pass thresholds, decoding and the prompt-set hash, with the opener's name.
  - It then runs the published test split once, as a bake-off run that can be reviewed.
  - Answers are screened against the reviewed reference answers: word recall and every reference clause cited.
  - A second opening for the same dataset version is refused. Retrying a failed job reuses the frozen protocol.
- **Release package:** `release.zip` plus an unpacked copy, holding:
  - `adapter/`;
  - `tokenizer/`: the base tokenizer, configuration and chat template, without weights;
  - `base-model.json`: repo, revision, SHA-256 of every file, license and its confirmation;
  - `dataset.json`, `training.json` and `metrics.jsonl`;
  - the evaluation reports with `REPORT.md` (base versus fine-tuned, per measure, with a verdict);
  - `samples.json`: five recorded greedy answers on validation prompts;
  - a model card with the known limitations, and `manifest.json` with SHA-256 for every file.
- **Restore check:**
  - Unzip into an empty folder and refuse unsafe paths.
  - Re-check every hash and find the imported base by revision and file hashes.
  - Assemble the model from the package tokenizer plus the base weights.
  - Regenerate the recorded samples, which must match exactly.
  - A tampered zip or changed output fails the check.
- **Not done:** an optional merged full-weight export; separate worker lanes, so Ask still waits while training runs.
- **Tests:**
  - 7 API tests (`test_evaluation_release.py`).
  - A training-runtime test showing the real generator applies the adapter reproducibly and measures general text.
  - 3 frontend service tests.
- **End-to-end check on the RTX 3060** through the real server and worker, on a throwaway database with a tiny random model. Every step completed:
  - train;
  - bake-off with base and adapter;
  - comparison and Ask;
  - final test (a second opening was refused);
  - release build;
  - restore check (2 of 2 samples reproduced).
- **Still needed for the exit:**
  - Run this flow with a real base and a real fine-tuned adapter.
  - Review the answers.
  - Record in the final report whether fine-tuning beat the zero-shot baseline.

## Delivery order

A (GPU) → B (import) → C (bake-off and go/no-go) → D (data, can start during A–C) → E (training) → F (evaluation and release). Phase D is the longest phase because it depends on human review.

## Risks

- **Small, narrow data:** a few hundred examples from four documents can lead to memorized phrasing and overconfident answers outside the source. Mitigate with insufficient-evidence examples, section-level splits and the zero-shot comparison.
- **Wrong citations:** fluent but unsupported answers are the main failure in this domain. Make clause support a hard acceptance gate, reviewed by a person.
- **Bangla quality of small models varies:** measure it in Phase C rather than assume it.
- **License:** some model licenses restrict certain uses or require attribution. Confirm before importing for anything beyond study.
- **VRAM:** 12 GiB limits bf16 LoRA to about 1–2B parameters at these sequence lengths. Larger bases need QLoRA, which adds `bitsandbytes` and slows training.

## Open decisions for the project owner

1. The use and license constraint: personal study only, or use inside an organization?
2. The domain reviewer, and how many examples they can review per week. This sets the dataset size and the schedule.
3. Pass thresholds for correctness, clause support and insufficient-evidence handling, fixed before Phase C.
