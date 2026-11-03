# Evaluation settings

Run `scripts/evaluate.py` with a configuration, checkpoint and task. The task selects the evaluation settings.

| Setting | Value |
| --- | --- |
| Temperature | 0.7 |
| Verification `K_v` | 5 |
| Verification threshold | 0.05 |
| Math budget | 2048 new tokens per question, excluding prompt |
| GLUE budget | 16 new tokens per question, excluding the prompt |
| Questions | Full dataset |
| Decoding seeds | 42, 123, 456 |

## Generation

Math and GLUE count appended output tokens and stop at the budget, including inside an accepted block. Prompt tokens and rejected drafts do not consume the output budget. EOS and answer patterns are checked at block ends. KV cache is enabled. Verification applies the LM head separately at each target position.

Math resets the selected seed for each question. GLUE uses seed plus question index, task-specific prompts and short-answer parsing. Result metadata records the budget unit, seed policy and stopping rule.

## Math scoring

`summary.results.accuracy` uses **final-answer / Math-Verify**. Extraction selects the final stated answer: a boxed/fbox expression, `####` answer, `Answer`/`Final answer` label, terminal conclusion or equation. Labels may be followed by a newline. It handles sentence punctuation, units, ordinal grades, presentation delimiters and trailing diagram code. Subsequent generated chat turns are excluded.

Extraction uses the response alone. Math-Verify compares the extracted value with the reference. Missing, incomplete, ambiguous, contradictory or unparseable final answers count as incorrect. Equivalent restatements are valid; an immediate rejection or conflicting equality invalidates the selected answer. The displayed answer is the value used for scoring. All methods use the same rule.

## Records and metrics

`per_question.jsonl` and the completed JSON contain identical question records. A complete math evaluation has 1319 GSM8K or 500 MATH500 questions, unique indices and `tokens == len(token_ids) <= 2048`. Evaluation stops on an error and records it in the journal.

Throughput is total generated tokens divided by total generation time. Acceptance is the mean per-question acceptance rate. GLUE reports accuracy and MCC for CoLA; accuracy, F1 and their mean for MRPC; and accuracy for RTE/WNLI. Select the aggregation field with `--metric`.

## Direct module calls

`python -m dualmtp.eval_math` requires `--cfg` and `--data`. Use `scripts/configuration.py export` to resolve a catalog first. Its `--max-gen-len` is a new-token budget from 1 to 2048. `dualmtp.eval_glue` accepts 1 to 16 new tokens with the same argument.

Attention selection tries SDPA, FlashAttention, then eager and records the selected backend. Direct module calls accept `--attention-backend auto|sdpa|flash_attention_2|eager` for math; the launcher selects attention automatically.
