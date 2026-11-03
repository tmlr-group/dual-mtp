#!/usr/bin/env python3
"""
Prepare GLUE data for NTP/MTP/DualMTP training and evaluation.
Downloads cola, mrpc, rte, wnli from HuggingFace, formats as
prompt-completion pairs, saves as parquet (training) and JSONL (evaluation).

Training parquet uses "problem"/"solution" columns so dualmtp.data's
ParquetDataset applies the chat template automatically.

Usage:
    python scripts/prepare_glue_tasks.py \
        --output_dir data/glue
"""

import os
import json
import argparse
import pandas as pd
from datasets import load_dataset


# ── Task definitions ──────────────────────────────────────────────────────────

TASK_INFO = {
    "cola": {
        "sentence1_key": "sentence",
        "sentence2_key": None,
        "label_map": {0: "unacceptable", 1: "acceptable"},
        "prompt_template": "Is the following sentence grammatically acceptable?\nSentence: {s1}\nAnswer:",
    },
    "mrpc": {
        "sentence1_key": "sentence1",
        "sentence2_key": "sentence2",
        "label_map": {0: "not_equivalent", 1: "equivalent"},
        "prompt_template": "Are the following two sentences equivalent?\nSentence 1: {s1}\nSentence 2: {s2}\nAnswer:",
    },
    "rte": {
        "sentence1_key": "sentence1",
        "sentence2_key": "sentence2",
        "label_map": {0: "yes", 1: "no"},  # 0=entailment→yes, 1=not_entailment→no
        "prompt_template": "Does the premise entail the hypothesis?\nPremise: {s1}\nHypothesis: {s2}\nAnswer:",
    },
    "wnli": {
        "sentence1_key": "sentence1",
        "sentence2_key": "sentence2",
        "label_map": {0: "no", 1: "yes"},
        "prompt_template": "Does the pronoun in sentence 2 refer to the same entity as in sentence 1?\nSentence 1: {s1}\nSentence 2: {s2}\nAnswer:",
    },

}


def format_prompt(example, task_info):
    """Format a single GLUE example as a prompt string."""
    s1 = example[task_info["sentence1_key"]]
    s2 = example.get(task_info["sentence2_key"], None)
    if s2 is not None:
        return task_info["prompt_template"].format(s1=s1, s2=s2)
    return task_info["prompt_template"].format(s1=s1)


def format_label(example, task_info):
    """Get the label text for a single GLUE example."""
    return task_info["label_map"][example["label"]]


def main():
    parser = argparse.ArgumentParser(description="Prepare GLUE task data")
    parser.add_argument("--output_dir", type=str, default="data/glue")
    parser.add_argument("--max_train_samples", type=int, default=0,
                        help="Max training samples per task (0 = all)")
    parser.add_argument("--tasks", nargs="+", choices=sorted(TASK_INFO), default=["cola", "mrpc", "rte", "wnli"])
    parser.add_argument("--revision", default="main", help="Dataset revision; pin a commit for repeat runs")
    args = parser.parse_args()

    train_dir = os.path.join(args.output_dir, "train")
    eval_dir = os.path.join(args.output_dir, "eval")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)


    for task_name in args.tasks:
        info = TASK_INFO[task_name]
        print(f"\n{'='*60}")
        print(f"  Processing GLUE/{task_name}")
        print(f"{'='*60}")

        ds = load_dataset("nyu-mll/glue", task_name, revision=args.revision)

        rows = [{"problem": format_prompt(ex, info), "solution": format_label(ex, info)}
                for ex in ds["train"]]
        if args.max_train_samples > 0:
            rows = rows[:args.max_train_samples]
        df = pd.DataFrame(rows)
        path = os.path.join(train_dir, f"{task_name}_train.parquet")
        df.to_parquet(path)
        print(f"  Train: {len(df)} samples → {path}")

        eval_path = os.path.join(eval_dir, f"{task_name}_eval.jsonl")
        count = 0
        skipped = 0
        with open(eval_path, "w") as f:
            for ex in ds["validation"]:
                label = ex["label"]
                if label not in info["label_map"]:
                    skipped += 1
                    continue
                record = {
                    "prompt": format_prompt(ex, info),
                    "label": label,
                    "label_text": format_label(ex, info),
                }
                f.write(json.dumps(record) + "\n")
                count += 1
        print(f"  Eval:  {count} samples → {eval_path} ({skipped} unlabeled skipped)")

    print(f"\n{'='*60}")
    print(f"  GLUE Data Preparation Complete")
    print(f"{'='*60}")
    print(f"  Training data: {train_dir}/")
    print(f"  Eval data:     {eval_dir}/")


if __name__ == "__main__":
    main()
