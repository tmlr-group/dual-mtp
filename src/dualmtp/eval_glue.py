#!/usr/bin/env python3
"""
GLUE task evaluation for NTP/MTP/DualMTP models.
Uses the shared generation module with task-specific prompts and a new-token budget.

Usage from the repository root:
    python scripts/evaluate.py \
        --config reproduction/configs/final/main_qwen2_5_7b.yaml \
        --experiment mtp_cola --method mtp \
        --checkpoint outputs/qwen7b_glue/mtp_cola \
        --task cola --data data/glue/eval/cola_eval.jsonl \
        --output-dir outputs/qwen7b_glue/mtp_cola_eval --execute
"""

import argparse
import json
import re
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import torch
import numpy as np

# Metrics
from sklearn.metrics import matthews_corrcoef, accuracy_score, f1_score

from dualmtp.evaluation_runtime import default_device, setup_logging
from dualmtp.generation import GenerationModel


class GLUEGenerationModel(GenerationModel):
    """Generate answers using the GLUE prompt supplied by the dataset."""

    max_new_tokens = 16

TASK_METRICS = {
    "cola": "matthews",
    "mrpc": "acc_f1",
    "rte": "accuracy",
    "wnli": "accuracy",
}


# ── Config loading ────────────────────────────────────────────────────────────

def load_config(path):
    import yaml
    with open(path, 'r') as f:
        return yaml.safe_load(f)


# ── Answer parsing ────────────────────────────────────────────────────────────

def _first_word(text):
    """Extract the first meaningful token from generated text."""
    text = text.strip().lower()
    # Remove leading punctuation/whitespace
    text = re.sub(r'^[\s,.:;!?\-]+', '', text)
    match = re.match(r'(\w+)', text)
    return match.group(1) if match else ""


def parse_classification_answer(text, task):
    text = text.strip().lower()
    first = _first_word(text)

    if task == "cola":
        # Label map: {0: "unacceptable", 1: "acceptable"}
        if first in ("acceptable", "yes", "correct", "1", "true"):
            return 1
        if first in ("unacceptable", "no", "incorrect", "0", "false"):
            return 0
        # Fallback: check full text
        if "unacceptable" in text:
            return 0
        if "acceptable" in text:
            return 1
        return 0

    elif task == "mrpc":
        # Label map: {0: "not_equivalent", 1: "equivalent"}
        if first in ("equivalent", "yes", "1", "true", "same"):
            return 1
        if first in ("not", "different", "no", "0", "false"):
            return 0
        # Fallback: check full text
        if "not_equivalent" in text or "not equivalent" in text or "different" in text:
            return 0
        if "equivalent" in text:
            return 1
        return 0

    elif task == "rte":
        # Label map: {0: "yes", 1: "no"}
        # 0 = entailment → "yes", 1 = not_entailment → "no"
        if first in ("yes", "entail", "entailment", "1", "true"):
            return 0
        if first in ("no", "not", "contradiction", "0", "false"):
            return 1
        # Fallback
        if "yes" in text or "entail" in text:
            return 0
        return 1

    elif task == "wnli":
        # Label map: {0: "no", 1: "yes"}
        if first in ("yes", "1", "true"):
            return 1
        if first in ("no", "0", "false"):
            return 0
        if "yes" in text:
            return 1
        return 0

    return -1


# ── Metric computation ────────────────────────────────────────────────────────

def compute_metrics(task, predictions, labels):
    metric = TASK_METRICS[task]
    preds = np.array(predictions)
    refs = np.array(labels)
    metrics = {"accuracy": float(accuracy_score(refs, preds))}
    if metric == "matthews":
        metrics["matthews_correlation"] = float(matthews_corrcoef(refs, preds))
    elif metric == "acc_f1":
        metrics["f1"] = float(f1_score(refs, preds))
        metrics["combined"] = (metrics["accuracy"] + metrics["f1"]) / 2
    return metrics


# ── Data loading ──────────────────────────────────────────────────────────────

def load_glue_eval_data(data_path, max_samples=0):
    samples = []
    with open(data_path, 'r') as f:
        for line in f:
            samples.append(json.loads(line.strip()))
    if max_samples > 0:
        samples = samples[:max_samples]
    return samples


# ── Main evaluation ───────────────────────────────────────────────────────────

def run_evaluation(args):
    if not 1 <= args.max_gen_len <= 16:
        raise ValueError("GLUE generation allows 1 to 16 new tokens per question")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logging("eval_glue", output_dir / "eval.log")

    logger.info("=" * 70)
    logger.info(f"GLUE Evaluation: {args.task}")
    logger.info("=" * 70)

    # Load config
    cfg = load_config(Path(args.cfg))
    model_name_or_path = args.model_path or cfg['model_name_or_path']
    head_config = cfg.get('head_config', {})

    device = default_device(args.npu_id)

    logger.info(f"  Model: {model_name_or_path}")
    logger.info(f"  Head:  {args.head_path or 'None (NTP)'}")
    logger.info(f"  LoRA:  {args.lora_path or 'None'}")
    logger.info(f"  Task:  {args.task}")
    logger.info(f"  Data:  {args.data}")
    logger.info(f"  Seed:  {args.seed}")
    logger.info(f"  Temperature: {args.temperature}")
    logger.info(f"  Device: {device}")

    # Use GLUE prompts and short-answer stopping rules.
    logger.info("Loading model via GLUEGenerationModel...")
    model = GLUEGenerationModel(
        model_name_or_path=model_name_or_path,
        head_path=args.head_path,
        head_config=head_config,
        lora_path=args.lora_path,
        device=device,
        dtype=torch.bfloat16,
        attention_backend="auto",
    )
    mode = model.mode
    logger.info(f"  Mode: {mode}")
    logger.info(f"  Attention backend: {model.attention_backend}")

    # Load data
    logger.info("Loading evaluation data...")
    samples = load_glue_eval_data(args.data, args.max_samples)
    if not samples:
        raise ValueError("Evaluation dataset contains no samples")
    journal_path = output_dir / 'per_question.jsonl'
    journal_path.touch(exist_ok=False)
    logger.info(f"  {len(samples)} samples")

    # Evaluate using model.generate() — identical to math eval
    logger.info("Running evaluation...")
    predictions = []
    labels = []
    results_detail = []
    total_time = 0.0
    total_acceptance = 0.0

    for sample_idx, sample in enumerate(tqdm(samples, desc=f"Eval {args.task}")):
        prompt = sample["prompt"]
        label = sample["label"]
        label_text = sample["label_text"]
        labels.append(label)

        try:
            # Use model.generate() — same method as math eval
            # Per-sample seed for reproducible but varied randomness
            result = model.generate(
                question=prompt,
                max_gen_len=args.max_gen_len,
                seed=args.seed + sample_idx,
                temperature=args.temperature,
            )

            gen_text = result["text"]
            if result["tokens"] != len(result["token_ids"]) or result["tokens"] > args.max_gen_len:
                raise ValueError("Generated token IDs do not satisfy the GLUE token budget")
            elapsed = result["time"]
            acc_rate = result.get("acceptance_rate", 0.0)
            total_time += elapsed
            if mode == "MTP":
                total_acceptance += acc_rate

            pred = parse_classification_answer(gen_text, args.task)

            predictions.append(pred)
            results_detail.append({
                "index": sample_idx,
                "question": prompt,
                "prompt": result["prompt"],
                "prompt_token_ids": result["prompt_token_ids"],
                "token_ids": result["token_ids"],
                "tokens": result["tokens"],
                "decode_seed": args.seed + sample_idx,
                "rng_state_sha256": result["rng_state_sha256"],
                "label": label,
                "label_text": label_text,
                "generated": gen_text,
                "prediction": pred,
                "time": elapsed,
                "acceptance_rate": acc_rate,
            })
            with journal_path.open('a', encoding='utf-8') as journal:
                journal.write(json.dumps(results_detail[-1], ensure_ascii=False) + '\n')

        except Exception as e:
            logger.error(f"Error: {e}")
            error_row = {"index": sample_idx, "question": prompt, "error": str(e)}
            with journal_path.open('a', encoding='utf-8') as journal:
                journal.write(json.dumps(error_row, ensure_ascii=False) + '\n')
            raise RuntimeError(f"Evaluation failed on sample {sample_idx}") from e

    # Compute metrics
    valid_mask = [p != -1 and p is not None for p in predictions]
    valid_preds = [p for p, m in zip(predictions, valid_mask) if m]
    valid_labels = [l for l, m in zip(labels, valid_mask) if m]
    metrics = compute_metrics(args.task, valid_preds, valid_labels)
    num_valid = len(valid_preds)

    # Summary
    avg_acceptance = total_acceptance / num_valid if mode == "MTP" and num_valid > 0 else None
    summary = {
        "status": "complete",
        "failed_samples": 0,
        "metadata": {"budget_unit": "generated_tokens", "max_gen_len": args.max_gen_len,
                     "prompt_included": False,
                     "seed_policy": "decode_seed_plus_question_index",
                     "eos_policy": "block_boundary"},
        "task": args.task,
        "mode": mode,
        "model": model_name_or_path,
        "head_path": args.head_path,
        "lora_path": args.lora_path,
        "seed": args.seed,
        "temperature": args.temperature,
        "total_samples": len(samples),
        "valid_predictions": num_valid,
        "metrics": metrics,
        "performance": {
            "total_time": total_time,
            "avg_acceptance_rate": avg_acceptance,
        },
        "timestamp": datetime.now().isoformat(),
    }

    # Log summary
    logger.info("\n" + "=" * 70)
    logger.info(f"RESULTS: {args.task} ({mode})")
    logger.info("=" * 70)
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    logger.info(f"  Valid predictions: {num_valid}/{len(samples)}")
    if avg_acceptance is not None:
        logger.info(f"  Avg acceptance rate: {avg_acceptance:.4f}")
    logger.info(f"  Total time: {total_time:.1f}s")

    # Save JSON
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"eval_results_{timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump({"summary": summary, "results": results_detail}, f, indent=2)
    logger.info(f"Saved results: {json_path}")

    # Save text report
    report_path = output_dir / f"eval_report_{timestamp}.txt"
    with open(report_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write(f"GLUE Evaluation Report: {args.task}\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Model: {model_name_or_path}\n")
        f.write(f"Mode: {mode}\n")
        f.write(f"Seed: {args.seed}\n")
        f.write(f"Temperature: {args.temperature}\n\n")
        f.write("Metrics:\n")
        for k, v in metrics.items():
            f.write(f"  {k}: {v:.4f}\n")
        f.write(f"\nValid: {num_valid}/{len(samples)}\n")
        if avg_acceptance is not None:
            f.write(f"Acceptance rate: {avg_acceptance:.4f}\n")
    logger.info(f"Saved report: {report_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="GLUE evaluation for NTP/MTP/DualMTP")
    parser.add_argument("--cfg", type=str, required=True, help="Model config YAML")
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--head-path", type=str, default=None, help="MTP head weights")
    parser.add_argument("--lora-path", type=str, default=None, help="LoRA adapter path")
    parser.add_argument("--task", type=str, required=True,
                        choices=sorted(TASK_METRICS))
    parser.add_argument("--data", type=str, required=True, help="Evaluation JSONL file")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--npu-id", type=int, default=0)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--max-gen-len", type=int, choices=range(1, 17), default=16,
                        help="Maximum new tokens per question (1–16), excluding the prompt")
    parser.add_argument("--max-samples", type=int, default=0, help="Max samples (0=all)")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature (0=greedy, >0=sampling)")
    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
