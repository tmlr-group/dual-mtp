"""Math evaluation with the main experiment decoding and answer scoring."""

import argparse
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import yaml
from datasets import load_dataset as hf_load_dataset
from tqdm import tqdm

from dualmtp.evaluation_runtime import default_device, empty_cache, setup_logging
from dualmtp.generation import GenerationModel
from dualmtp.rewards import SCORING_PROTOCOL, score_answer
from dualmtp.utils import to_namespace


def load_config(cfg_path: Path):
    """Load configuration from YAML file."""
    with cfg_path.open("r", encoding="utf-8") as f:
        return to_namespace(yaml.safe_load(f))


class MathGenerationModel(GenerationModel):
    """Generate mathematical solutions with a strict new-token budget."""

    default_early_stop_patterns = (r'\\boxed\{[^}]+\}', r'####')

    def prepare_prompt(self, question: str) -> str:
        """Prepare prompt with chat template."""
        messages = [{"role": "user", "content": question  + r" Let's think step by step and output the final answer within \\boxed{}."
                     }]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        return text


def extract_gsm8k_answer(answer_text: str) -> str:
    """
    Extract the final numerical answer from GSM8K answer format.
    
    GSM8K answers have format: "reasoning steps... #### <final_answer>"
    
    Args:
        answer_text: Full answer string from GSM8K dataset
    
    Returns:
        The final numerical answer after ####
    """
    if "####" in str(answer_text):
        return str(answer_text).split("####")[-1].strip()
    return str(answer_text).strip()


def _dataset_records(path):
    """Read indexed records from JSONL, JSON, Parquet, or a local dataset directory."""
    if path.is_dir():
        test_shards = sorted((path / "main").glob("test*.parquet"))
        if test_shards:
            try:
                records = list(enumerate(hf_load_dataset(str(path), split="test")))
                if records:
                    return records
            except (OSError, ValueError, RuntimeError) as exc:
                logging.warning("Could not load the HuggingFace test split: %s", exc)
            return list(enumerate(row for shard in test_shards
                                  for _, row in _dataset_records(shard)))

        jsonl = next((path / name for name in ("test.jsonl", "train.jsonl", "data.jsonl")
                      if (path / name).is_file()), None)
        parquet = next(iter(sorted(path.glob("**/*.parquet"))), None)
        candidates = [jsonl, parquet]
        candidates.extend(sorted(path.glob("*.json")))
        for candidate in dict.fromkeys(p for p in candidates if p is not None):
            try:
                records = _dataset_records(candidate)
            except json.JSONDecodeError:
                continue
            if records:
                return records
        return []

    if path.suffix == ".parquet":
        return list(pd.read_parquet(path).iterrows())
    if path.suffix == ".json":
        records = json.loads(path.read_text(encoding="utf-8"))
        return list(enumerate(records)) if isinstance(records, list) else []
    if path.suffix == ".jsonl":
        records = []
        with path.open(encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                try:
                    records.append((index, json.loads(line)))
                except json.JSONDecodeError:
                    continue
        return records
    raise ValueError(f"Unsupported dataset format: {path}. Use JSONL, JSON, or Parquet.")


def load_dataset(dataset_path: str) -> Tuple[List[Dict], Dict[int, str]]:
    """Load questions and answers, retaining source row indices and sample order."""
    records = _dataset_records(Path(dataset_path))
    if not records:
        raise ValueError(f"Dataset contains no questions: {dataset_path}")
    questions = []
    answers = {}
    for index, row in records:
        questions.append({"question": row.get("question", row.get("problem", "")),
                          "index": index})
        if "answer" in row:
            answers[index] = extract_gsm8k_answer(row["answer"])
    return questions, answers


def dataset_fingerprint(path, questions, answers):
    """Hash file bytes, or the ordered evaluation records loaded from a directory."""
    path = Path(path)
    if path.is_file():
        return 'file_bytes', hashlib.sha256(path.read_bytes()).hexdigest()
    records = [{**item, 'ground_truth': answers.get(item['index'])} for item in questions]
    encoded = json.dumps(records, ensure_ascii=False, sort_keys=True,
                         separators=(',', ':')).encode('utf-8')
    return 'evaluation_records', hashlib.sha256(encoded).hexdigest()


def run_evaluation(args):
    """Run the evaluation."""
    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    logger = setup_logging("eval_math", output_dir / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log", args.log_level)
    
    logger.info("=" * 80)
    logger.info("Math evaluation")
    logger.info("=" * 80)
    
    # Load config
    logger.info("\n[1/4] Loading configuration...")
    cfg = load_config(Path(args.cfg))
    
    # Determine model path: CLI argument overrides config
    model_name_or_path = args.model_path if args.model_path else cfg.model_name_or_path
    
    # Log configuration
    logger.info(f"Configuration:")
    logger.info(f"  Config file: {args.cfg}")
    logger.info(f"  Model path: {model_name_or_path}" + (" (from CLI)" if args.model_path else " (from config)"))
    logger.info(f"  Head path: {args.head_path or 'None (NTP mode)'}")
    logger.info(f"  LoRA path: {args.lora_path or 'None'}")
    logger.info(f"  Dataset: {args.data}")
    logger.info(f"  Temperature: {args.temperature}")
    logger.info(f"  Max generation length: {args.max_gen_len}")
    logger.info(f"  Requested attention backend: {args.attention_backend}")
    logger.info(f"  Output directory: {args.output_dir}")
    
    # Get head config from cfg if available
    head_config = None
    if hasattr(cfg, 'head_config'):
        head_config = {"rank": getattr(cfg.head_config, 'rank', 512)}
    
    # Build model
    logger.info("[2/4] Building model...")
    model_device = default_device(args.npu_id)
    model = MathGenerationModel(
        model_name_or_path=model_name_or_path,
        head_path=args.head_path,
        head_config=head_config,
        lora_path=args.lora_path,
        device=model_device,
        attention_backend=args.attention_backend,
        residual_lmhead=args.residual_lmhead,
    )
    logger.info(f"  Mode: {model.mode}")
    logger.info(f"  Attention backend: {model.attention_backend}")
    
    # Load dataset
    logger.info("[3/4] Loading dataset...")
    questions, gt = load_dataset(args.data)
    
    if args.num_questions > 0:
        questions = questions[:args.num_questions]
    if not questions:
        raise ValueError("Evaluation dataset contains no questions")
    if len({item['index'] for item in questions}) != len(questions):
        raise ValueError("Evaluation question indices must be unique")
    data_hash_kind, data_hash = dataset_fingerprint(args.data, questions, gt)
    journal_path = output_dir / 'per_question.jsonl'
    journal_path.touch(exist_ok=False)
    
    logger.info(f"  Total questions: {len(questions)}")
    logger.info(f"  Ground truth available: {len(gt)}")
    
    # Run evaluation
    logger.info(f"[4/4] Running evaluation...")
    
    results = []
    correct_count = 0
    total_time = 0.0
    total_tokens = 0
    total_acceptance = 0.0
    
    for item in tqdm(questions, desc="Evaluating"):
        question = item["question"]
        idx = item["index"]
        
        empty_cache()
        
        try:
            result = model.generate(
                question=question,
                max_gen_len=args.max_gen_len,
                seed=args.seed,
                temperature=args.temperature,
            )
            
            ids = result["token_ids"]
            if result["tokens"] != len(ids) or any(type(t) is not int or t < 0 for t in ids):
                raise ValueError("Invalid original token IDs or token count")
            if len(ids) > args.max_gen_len:
                raise ValueError("Generated response exceeds the token budget")
            if idx not in gt:
                raise ValueError("Missing reference answer")
            score = score_answer(result["text"], gt[idx])
            is_correct = score["correct"]
            correct_count += int(is_correct)
            answer = score["answer"]
            
            # Accumulate metrics
            total_time += result["time"]
            total_tokens += result["tokens"]
            if "acceptance_rate" in result:
                total_acceptance += result["acceptance_rate"]
            
            results.append({
                "index": idx,
                "question": question,
                "ground_truth": gt.get(idx, "N/A"),
                "model_answer": answer,
                "correct": is_correct,
                "answer_source": score["answer_source"],
                "score_status": score["status"],
                "decode_seed": args.seed,
                "full_response": result["text"],
                **{k: v for k, v in result.items() if k != "text"}
            })
            with journal_path.open('a', encoding='utf-8') as journal:
                journal.write(json.dumps(results[-1], ensure_ascii=False) + '\n')
            
        except Exception as e:
            logger.error(f"Error processing question {idx}: {e}")
            error_row = {"index": idx, "question": question, "error": str(e)}
            with journal_path.open('a', encoding='utf-8') as journal:
                journal.write(json.dumps(error_row, ensure_ascii=False) + '\n')
            raise RuntimeError(f"Evaluation failed on question {idx}") from e
    
    # Compute summary statistics
    num_evaluated = len(results)
    accuracy = correct_count / num_evaluated * 100 if num_evaluated > 0 else 0
    avg_throughput = total_tokens / total_time if total_time > 0 else 0
    avg_acceptance = total_acceptance / num_evaluated if num_evaluated > 0 else 0
    
    summary = {
        "status": "complete",
        "failed_samples": 0,
        "metadata": {
            "model": model_name_or_path,
            "mode": model.mode,
            "attention_backend": model.attention_backend,
            "scoring_protocol": SCORING_PROTOCOL,
            "scorer_sha256": hashlib.sha256((Path(__file__).parent / 'rewards/final_answer.py').read_bytes()).hexdigest(),
            "config_sha256": hashlib.sha256(Path(args.cfg).read_bytes()).hexdigest(),
            "data_sha256": data_hash,
            "data_sha256_kind": data_hash_kind,
            "temperature": args.temperature,
            "max_gen_len": args.max_gen_len,
            "budget_unit": "generated_tokens",
            "prompt_included_in_budget": False,
            "seed_policy": "reset_to_decode_seed_for_each_question",
            "eos_policy": "block_boundary",
            "token_ids": "original_generation_ids",
            "seed": args.seed,
            "evaluation_date": datetime.now().isoformat(),
            "head_path": args.head_path,
        },
        "results": {
            "total_questions": len(questions),
            "evaluated": num_evaluated,
            "correct": correct_count,
            "accuracy": accuracy,
        },
        "performance": {
            "total_time": total_time,
            "total_tokens": total_tokens,
            "avg_throughput": avg_throughput,
            "avg_acceptance_rate": avg_acceptance if model.mode == "MTP" else None,
        }
    }
    
    # Print summary
    logger.info("\n" + "=" * 80)
    logger.info("EVALUATION SUMMARY")
    logger.info("=" * 80)
    logger.info(f"Mode: {model.mode}")
    logger.info(f"Attention backend: {model.attention_backend}")
    logger.info(f"Temperature: {args.temperature}")
    logger.info(f"\nAccuracy: {correct_count}/{num_evaluated} ({accuracy:.1f}%)")
    logger.info(f"\nPerformance:")
    logger.info(f"  Total Time: {total_time:.2f}s")
    logger.info(f"  Total Tokens: {total_tokens}")
    logger.info(f"  Avg Throughput: {avg_throughput:.2f} tokens/sec")
    if model.mode == "MTP":
        logger.info(f"  Avg Acceptance Rate: {avg_acceptance:.2%}")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # JSON results
    json_path = output_dir / f"eval_results_{timestamp}.json"
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            "summary": summary,
            "results": results
        }, f, ensure_ascii=False, indent=2)
    logger.info(f"\n✓ Saved JSON results to {json_path}")
    
    # Text report
    report_path = output_dir / f"eval_report_{timestamp}.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("Evaluation Report\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("CONFIGURATION\n")
        f.write("-" * 80 + "\n")
        for key, value in summary["metadata"].items():
            f.write(f"{key}: {value}\n")
        
        f.write("\nRESULTS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total questions: {summary['results']['total_questions']}\n")
        f.write(f"Evaluated: {summary['results']['evaluated']}\n")
        f.write(f"Correct: {summary['results']['correct']}\n")
        f.write(f"Accuracy: {summary['results']['accuracy']:.1f}%\n")
        
        f.write("\nPERFORMANCE\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total time: {summary['performance']['total_time']:.2f}s\n")
        f.write(f"Total tokens: {summary['performance']['total_tokens']}\n")
        f.write(f"Avg throughput: {summary['performance']['avg_throughput']:.2f} tokens/sec\n")
        if summary['performance']['avg_acceptance_rate'] is not None:
            f.write(f"Avg acceptance rate: {summary['performance']['avg_acceptance_rate']:.2%}\n")
        
        f.write("\nDETAILED RESULTS\n")
        f.write("-" * 80 + "\n")
        for r in results:
            if "error" in r:
                f.write(f"\nQ{r['index']}: ERROR - {r['error']}\n")
            else:
                status = "✓" if r.get("correct", False) else "✗"
                f.write(f"\nQ{r['index']} [{status}]\n")
                f.write(f"  Question: {r['question']}\n")
                f.write(f"  Ground Truth: {r['ground_truth']}\n")
                f.write(f"  Model Answer: {r['model_answer']}\n")
                f.write(f"  Tokens: {r['tokens']}, Time: {r['time']:.2f}s\n")
    
    logger.info(f"✓ Saved text report to {report_path}")
    
    return summary


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Math evaluation with NTP or MTP generation"
    )
    parser.add_argument(
        "--cfg",
        required=True,
        help="Config YAML path"
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Path to model (overrides model_name_or_path in config file if provided)"
    )
    parser.add_argument(
        "--head-path",
        default=None,
        help="Path to MTP head weights (if not specified, use NTP mode)"
    )
    parser.add_argument(
        "--lora-path",
        default=None,
        help="Path to LoRA adapter (optional)"
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Path to dataset (jsonl, json, or parquet)"
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=-1,
        help="Number of questions to evaluate (-1 for all)"
    )
    parser.add_argument(
        "--max-gen-len",
        type=int,
        default=2048,
        help="Maximum new tokens per question, excluding the prompt (1–2048)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (0 for greedy)"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/eval_results",
        help="Directory to save evaluation results"
    )
    parser.add_argument(
        "--attention-backend",
        choices=("auto", "sdpa", "flash_attention_2", "eager"),
        default="auto",
        help="Attention backend (auto tries SDPA, FlashAttention, then eager)"
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    parser.add_argument(
        "--npu_id",
        type=int,
        default=None,
        help="NPU device ID (e.g. 0-7)"
    )
    parser.add_argument(
        "--residual-lmhead",
        action="store_true",
        help="Use residual lm_head mode: head_logits = head(h) + lm_head(h)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(args)
