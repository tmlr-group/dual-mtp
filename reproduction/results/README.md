# Reference results

| File | Contents |
| --- | --- |
| [REFERENCE_ACCURACY.md](REFERENCE_ACCURACY.md) | All six main-table task scores and averages |
| [main_table.json](main_table.json) | 20 model/method rows, task scores, SD and evaluation counts |
| [glue_scores.json](glue_scores.json) | 80 GLUE cells and 238 per-seed scores |
| [accuracy_cells.json](accuracy_cells.json) | 147 main/appendix accuracy cells |
| [table5_accuracy.json](table5_accuracy.json) | Draft-head count sweep: 20 configurations and 60 per-seed results |
| [performance.json](performance.json) | Reported throughput, speedup and acceptance values |
| [datasets.json](datasets.json) | Dataset checksums and dimensions |

Math uses a 2048-new-token budget and final-answer; GLUE uses a 16-new-token budget and classification parsing. Prompts are excluded from both budgets. Task scores and acceptance rates are percentages; throughput is tokens per second and speedup is relative to Base. [Reproduction instructions](../../docs/PAPER_REPRODUCTION.md) define evaluation counts and SD conventions.
