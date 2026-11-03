# Dual-MTP

Code for **On the Information Loss of Multi-Token Prediction: Origin and Solution** (NeurIPS 2026).

Tangyu Jiang, Zhanke Zhou, Haodi Wang, Yiu-ming Cheung, Xiaohua Jia, **Bo Han** (corresponding author).

Dual-MTP trains shared draft heads on full and masked context views for speculative decoding. This repository provides training and evaluation scripts for NTP, MTP, and Dual-MTP on math reasoning and GLUE tasks. Dual-MTP enables causal prefix reuse (CPR) by default.

## Install

Run from the repository root on Linux with Python 3.10 or 3.11 and a CUDA GPU:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1
python -m pip install -e '.[dev]'
```

Dependency versions and supported ranges are listed in [pyproject.toml](pyproject.toml). For Ascend, install the matching PyTorch/torch_npu/CANN environment first, then use `pip install -e . --no-deps`.

## Train

Download the model before training. This example uses the default cache-based CPR backend:

```bash
hf download Qwen/Qwen2.5-1.5B-Instruct
python scripts/prepare_math_data.py --task math
python scripts/train.py --config configs/examples/qwen1_5b_math_dual.yaml \
  --method dual --output-dir outputs/qwen1_5b_math_dual --gpu 0 --execute
```

The two examples are `qwen1_5b_math_dual.yaml` (Dual-MTP with CPR enabled) and `qwen1_5b_math_mtp.yaml` (MTP). CPR shares prefix computation between Dual-MTP's two training views. Its default backend is `cache`; see [CPR settings](docs/PAPER_REPRODUCTION.md#causal-prefix-reuse) for the optional FlexAttention backend.

Training saves the LoRA adapter and draft heads (`dualmtp_lm_head.safetensors`). To resume an interrupted run, repeat its training command with `--resume`.

The scripts infer NTP, MTP or Dual-MTP from the configuration. An optional `--method` must agree with its objective.

Without a new or pretrained LoRA adapter, training saves the model and tokenizer in `backbone/`. The same evaluation command loads that model directly.

## Evaluate

```bash
python scripts/evaluate.py --config configs/examples/qwen1_5b_math_dual.yaml \
  --method dual --checkpoint outputs/qwen1_5b_math_dual \
  --task math --data data/math500_test.jsonl --seed 42 \
  --output-dir outputs/qwen1_5b_math_dual_eval --execute
```

Math evaluation uses temperature 0.7, `K_v=5`, threshold 0.05, and at most **2048 new tokens per question, excluding the prompt**. It checks EOS and answer patterns at block ends. **Final-answer scoring / Math-Verify** extracts and scores the stated final answer. GLUE uses task-specific prompts and metrics with at most **16 new tokens per question, excluding the prompt**. See [evaluation settings](reproduction/configs/EVALUATION.md).

Each question is saved in `per_question.jsonl` with its full response, generated token IDs, prompt and prompt IDs, decoding seed, RNG-state hash, extracted answer and score. The completed JSON contains the same records. Use a separate output directory for each run.

## Reproduce the paper

Select a model and experiment from the [configuration catalog](reproduction/configs/final/README.md). For example, to reproduce the Qwen2.5-7B MATH500 run:

```bash
CFG=reproduction/configs/final/main_qwen2_5_7b.yaml
hf download Qwen/Qwen2.5-7B-Instruct
python scripts/prepare_math_data.py --task math
python scripts/train.py --config "$CFG" --experiment dual_math500 --method dual \
  --output-dir outputs/paper/qwen7b_math --execute
for seed in 42 123 456; do
  python scripts/evaluate.py --config "$CFG" --experiment dual_math500 --method dual \
    --checkpoint outputs/paper/qwen7b_math --task math --data data/math500_test.jsonl \
    --seed "$seed" --output-dir "outputs/paper/qwen7b_math_eval_${seed}" --execute
done
python scripts/aggregate_runs.py --metric summary.results.accuracy --ddof 0 \
  --files outputs/paper/qwen7b_math_eval_42/eval_results_*.json \
          outputs/paper/qwen7b_math_eval_123/eval_results_*.json \
          outputs/paper/qwen7b_math_eval_456/eval_results_*.json \
  --output outputs/paper/qwen7b_math_accuracy.json
```

Dual-MTP catalog entries enable cache CPR and disable gradient checkpointing. NTP/MTP entries keep CPR off. Evaluation selects the math or GLUE settings from `--task`. [Paper reproduction](docs/PAPER_REPRODUCTION.md) describes checkpoints, evaluation counts, statistics and dataset checksums. Use `--ddof 1` for the 1B/1.5B main-table math cells and `--ddof 0` for 7B/8B. Omit `--execute` to inspect settings. For an existing checkpoint, start with the evaluation command.

[Reference accuracy](reproduction/results/REFERENCE_ACCURACY.md) and the machine-readable results in `reproduction/results/` cover the main table, appendix accuracy cells and per-seed results for the draft-head count sweep. The training and evaluation scripts support NTP, MTP and Dual-MTP; Medusa is included as reference results. Download model weights separately.

## Tests and license

```bash
python -m pytest -q
python -m ruff check src tests scripts
```

CPU tests use small local models. FlexAttention execution tests require CUDA and skip when it is unavailable.

The project uses the [MIT license](LICENSE). See [NOTICE](NOTICE) for dependency, model and dataset licensing information.
