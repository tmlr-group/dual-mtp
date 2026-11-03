"""Prepare public MATH/MATH500 and GSM8K splits, with source/output manifests."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
            "number_theory", "prealgebra", "precalculus")


def write_rows(path: Path, rows: list[dict]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        import pandas as pd
        pd.DataFrame(rows).to_parquet(path, index=False)
    else:
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"file": path.name, "rows": len(rows),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("math", "gsm8k", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--math-revision", default="main")
    parser.add_argument("--math500-revision", default="main")
    parser.add_argument("--gsm8k-revision", default="main")
    args = parser.parse_args()
    from datasets import load_dataset
    from huggingface_hub import HfApi
    manifest = {"sources": [], "outputs": []}
    revisions = {}

    def load(repo, subset, split, revision):
        key = (repo, revision)
        if key not in revisions:
            revisions[key] = HfApi().dataset_info(repo, revision=revision).sha
        resolved = revisions[key]
        ds = load_dataset(repo, subset, split=split, revision=resolved)
        manifest["sources"].append({"dataset": repo, "subset": subset, "split": split,
                                    "revision": resolved, "rows": len(ds),
                                    "fingerprint": ds._fingerprint})
        return ds

    def save(relative, rows, expected):
        if len(rows) != expected:
            raise ValueError(f"{relative}: expected {expected} rows, got {len(rows)}")
        entry = write_rows(args.output_dir / relative, rows)
        entry["file"] = relative
        manifest["outputs"].append(entry)

    if args.task in ("math", "all"):
        rows = []
        for subset in SUBJECTS:
            ds = load("EleutherAI/hendrycks_math", subset, "train", args.math_revision)
            rows.extend({"problem": r["problem"], "solution": r["solution"]} for r in ds)
        save("math_train_7500.parquet", rows, 7500)
        test = load("HuggingFaceH4/MATH-500", "default", "test", args.math500_revision)
        save("math500_test.jsonl", [dict(r) for r in test], 500)
    if args.task in ("gsm8k", "all"):
        train = load("openai/gsm8k", "main", "train", args.gsm8k_revision)
        test = load("openai/gsm8k", "main", "test", args.gsm8k_revision)
        save("gsm8k/main/train-00000-of-00001.parquet", [dict(r) for r in train], 7473)
        save("gsm8k/test.jsonl", [dict(r) for r in test], 1319)
    path = args.output_dir / f"{args.task}_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved data and manifest: {path}")


if __name__ == "__main__":
    main()
