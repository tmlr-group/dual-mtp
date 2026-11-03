# Paper reproduction

Run commands from the repository root after [installation](../README.md#install). Select a training recipe from the [catalog](../reproduction/configs/final/README.md).

## Data and models

```bash
python scripts/prepare_math_data.py --task all
python scripts/prepare_glue_tasks.py --tasks cola mrpc rte wnli
python scripts/verify_data.py --data-root data --manifest data/all_manifest.json \
  --dataset math500_test.jsonl --dataset math_train_7500.parquet \
  --dataset gsm8k/test.jsonl
```

The verification command checks the prepared files against `data/all_manifest.json`, which records their hashes and source revisions. Pass `data/math500_test.jsonl` or `data/gsm8k/test.jsonl` to `--data` for evaluation. The paper's dataset checksums, row counts and columns are in [datasets.json](../reproduction/results/datasets.json); `verify_data.py` uses that catalog when `--manifest` is omitted. GLUE accepts `--revision COMMIT`.

Use `--model-path /path/to/snapshot` to select a local model. The 8B model is `meta-llama/Meta-Llama-3-8B-Instruct`. Use `--device-type npu --gpu DEVICE_INDEX` for Ascend NPU.

## Training and evaluation

The `main_*.yaml` catalogs contain the math reasoning and GLUE training recipes. Experiment IDs combine method and task, such as `dual_math500`, `mtp_gsm8k` and `ntp_cola`. The launcher infers the method from the objective. Base rows use the NTP adapter. Commands are in the [README](../README.md#reproduce-the-paper).

Dual-MTP recipes enable cache CPR and disable gradient checkpointing. NTP/MTP recipes use gradient checkpointing with CPR off. Catalogs use summed microbatch gradients for the custom MTP losses; standalone examples use mean gradient accumulation. The trainer seed is 42. Use `--resume` to continue training from a saved checkpoint.

For math, evaluate the complete MATH500 (500 questions) or GSM8K (1319 questions) test set with decoding seeds 42, 123 and 456. Each question has a budget of 2048 new tokens excluding the prompt. Temperature is 0.7, `K_v=5` and threshold 0.05. The budget can end inside an accepted block; EOS and answer patterns are checked at block ends. Math resets the decoding seed for each question. GLUE uses seed plus question index and a strict 16-new-token budget excluding the prompt. All math methods use final-answer. See [evaluation settings](../reproduction/configs/EVALUATION.md).

An MTP or Dual-MTP checkpoint includes its LoRA adapter and draft heads. Evaluate an existing checkpoint directly with `--checkpoint`. Qwen7B and Llama8B MTP math/GSM8K catalog aliases share one training recipe and checkpoint. Qwen2.5-1.5B MATH500 MTP and Dual-MTP have different full-loss weights. Qwen2.5-7B GSM8K MTP uses MATH7500 training data; Dual-MTP uses GSM8K.

## Causal prefix reuse

Dual-MTP uses `causal_prefix_reuse.enabled: true`, `backend: cache`, and `training_args.gradient_checkpointing: false`. Setting `enabled: false` computes the full and masked views in separate forwards.

Both CPR backends support Qwen2/Llama with full attention on a single device. The cache backend supports CPU/CUDA and any microbatch size. For packed FlexAttention, set `backend: flex`, `per_device_train_batch_size: 1`, and `gradient_accumulation_steps: 16` in the example configuration to retain its effective batch of 16. FlexAttention requires CUDA and zero attention dropout.

The default `gradient_equivalence: expectation` permits LoRA dropout; `pathwise` requires dropout to be zero. Unsupported settings use separate forwards. `training_config.json` records the effective CPR settings and fallback reason.

## Evaluation counts and statistics

Main-table math cells normally aggregate three decoding seeds. The following cells aggregate nine evaluations: three checkpoints, each evaluated with seeds 42, 123 and 456.

| Catalog | Experiment | Checkpoints | Evaluation data |
| --- | --- | ---: | --- |
| `main_llama3_2_1b.yaml` | `mtp_gsm8k` | 3 | `data/gsm8k/test.jsonl` |
| `main_qwen2_5_1_5b.yaml` | `ntp_math500` | 3 | `data/math500_test.jsonl` |

Write each checkpoint/seed combination to its own directory. Aggregate the selected evaluation files:

```bash
python scripts/aggregate_runs.py --metric summary.results.accuracy --ddof 0 \
  --files outputs/paper/qwen7b_math_eval_42/eval_results_*.json \
          outputs/paper/qwen7b_math_eval_123/eval_results_*.json \
          outputs/paper/qwen7b_math_eval_456/eval_results_*.json \
  --output outputs/accuracy_summary.json
```

For main-table cells, 1B/1.5B use sample SD (`--ddof 1`) and 7B/8B use population SD (`--ddof 0`) across their evaluation records. The draft-head count sweep uses sample SD across three decoding seeds. The main table’s `Avg.` is the arithmetic mean of the six task scores. Speedup is the ratio of throughput means. Round after computing at full precision. [Reference results](../reproduction/results/README.md) include values, evaluation counts and source hashes.

GLUE reference scores use accuracy, except Llama-3-8B Base/MTP/Dual-MTP MRPC, which use (accuracy + F1) / 2. Each cell has seeds 42, 123 and 456 except Llama-3-8B Base/MRPC (42, 456) and Dual-MTP/CoLA (42, 123). Per-seed scores and result hashes are in [glue_scores.json](../reproduction/results/glue_scores.json).

## Saved generations

Each record contains `token_ids`, `tokens`, full response, prompt and prompt IDs, decoding seed, post-generation RNG-state hashes, extracted answer and score. `per_question.jsonl` saves completed questions incrementally; `eval_results_*.json` contains the full run. An interrupted run leaves its journal and error record.

`data_sha256` hashes the input file bytes, or the ordered evaluated questions, indices and reference answers for a directory input. `data_sha256_kind` records which representation was hashed.

Verify a complete run before aggregation (use 1319 for GSM8K):

```bash
python scripts/verify_math_results.py --input outputs/eval/eval_results_TIMESTAMP.json \
  --expected-questions 500 --output outputs/eval/integrity.json
```

This checks question indices, journal/final equality, `tokens == len(token_ids) <= 2048`, and final-answer scores.

## Inspect or export settings

```bash
python scripts/configuration.py list reproduction/configs/final/main_qwen2_5_7b.yaml
python scripts/configuration.py show reproduction/configs/final/main_qwen2_5_7b.yaml --experiment dual_math500
python scripts/configuration.py export reproduction/configs/final/main_qwen2_5_7b.yaml \
  --experiment dual_math500 --output outputs/configs/qwen7b_math.yaml
```

Catalog settings are `defaults` merged with one experiment. Exported YAMLs use the same training and evaluation scripts.
