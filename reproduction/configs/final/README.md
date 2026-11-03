# Final configuration catalog

[Final paper settings](../README.md) · [Commands](../../../docs/PAPER_REPRODUCTION.md)

Resolve one file with `--experiment ID`. Settings equal `defaults` merged recursively with that experiment. `configuration.py show` prints the complete configuration.

**Dual-MTP enables CPR (`cache`) by default and disables gradient checkpointing.** NTP/MTP use gradient checkpointing with CPR off. The tables below list both settings for each experiment.

See [evaluation counts and statistics](../../../docs/PAPER_REPRODUCTION.md#evaluation-counts-and-statistics) for aggregation details. `scripts/evaluate.py --seed` selects the decoding seed. Math uses a 2048-new-token limit; GLUE uses 16 new tokens per question, excluding the prompt.

For Qwen2.5-7B and Llama-3-8B MTP, `mtp_math500` and `mtp_gsm8k` share one training configuration through a YAML anchor. Train once and evaluate that checkpoint on both tasks.

## main_llama3_2_1b

Llama-3.2-1B — [main_llama3_2_1b.yaml](main_llama3_2_1b.yaml)

| Experiment ID | D | Backbone / head LR | Effective batch per device | CPR | Gradient checkpointing |
| --- | ---: | --- | ---: | --- | --- |
| `ntp_math500` | 0 | 0.0003 / N/A | 16 | Disabled | Enabled |
| `ntp_gsm8k` | 0 | 0.0003 / N/A | 16 | Disabled | Enabled |
| `ntp_cola` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_mrpc` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_rte` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_wnli` | 0 | 0.0005 / N/A | 16 | Disabled | Enabled |
| `mtp_math500` | 3 | 0.0003 / 0.0015 | 16 | Disabled | Enabled |
| `mtp_gsm8k` | 3 | 0.0003 / 0.0015 | 16 | Disabled | Enabled |
| `mtp_cola` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_mrpc` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_rte` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_wnli` | 3 | 0.0005 / 0.0025 | 16 | Disabled | Enabled |
| `dual_math500` | 3 | 0.0003 / 0.0015 | 16 | Enabled (cache) | Disabled |
| `dual_gsm8k` | 3 | 0.0003 / 0.003 | 16 | Enabled (cache) | Disabled |
| `dual_cola` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_mrpc` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_rte` | 3 | 0.0002 / 0.002 | 16 | Enabled (cache) | Disabled |
| `dual_wnli` | 3 | 0.0005 / 0.0025 | 16 | Enabled (cache) | Disabled |

## main_qwen2_5_1_5b

Qwen2.5-1.5B — [main_qwen2_5_1_5b.yaml](main_qwen2_5_1_5b.yaml)

| Experiment ID | D | Backbone / head LR | Effective batch per device | CPR | Gradient checkpointing |
| --- | ---: | --- | ---: | --- | --- |
| `ntp_math500` | 0 | 0.0003 / N/A | 16 | Disabled | Enabled |
| `ntp_gsm8k` | 0 | 0.0003 / N/A | 16 | Disabled | Enabled |
| `ntp_cola` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_mrpc` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_rte` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_wnli` | 0 | 0.0005 / N/A | 16 | Disabled | Enabled |
| `mtp_math500` | 3 | 0.0003 / 0.0015 | 16 | Disabled | Enabled |
| `mtp_gsm8k` | 3 | 0.0003 / 0.0015 | 16 | Disabled | Enabled |
| `mtp_cola` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_mrpc` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_rte` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_wnli` | 3 | 0.0005 / 0.0025 | 16 | Disabled | Enabled |
| `dual_math500` | 3 | 0.0003 / 0.0015 | 16 | Enabled (cache) | Disabled |
| `dual_gsm8k` | 3 | 0.0003 / 0.0015 | 16 | Enabled (cache) | Disabled |
| `dual_cola` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_mrpc` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_rte` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_wnli` | 3 | 0.0005 / 0.0025 | 16 | Enabled (cache) | Disabled |

## main_deepseek_r1_distill_qwen_7b

DeepSeek-R1-Distill-Qwen-7B — [main_deepseek_r1_distill_qwen_7b.yaml](main_deepseek_r1_distill_qwen_7b.yaml)

| Experiment ID | D | Backbone / head LR | Effective batch per device | CPR | Gradient checkpointing |
| --- | ---: | --- | ---: | --- | --- |
| `ntp_gsm8k` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_cola` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_mrpc` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_rte` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_wnli` | 0 | 0.0005 / N/A | 16 | Disabled | Enabled |
| `mtp_math500` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_gsm8k` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_cola` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_mrpc` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_rte` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_wnli` | 3 | 0.0005 / 0.0025 | 16 | Disabled | Enabled |
| `dual_math500` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_gsm8k` | 3 | 0.0002 / 0.002 | 16 | Enabled (cache) | Disabled |
| `dual_cola` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_mrpc` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_rte` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_wnli` | 3 | 0.0005 / 0.0025 | 16 | Enabled (cache) | Disabled |

## main_qwen2_5_7b

Qwen2.5-7B — [main_qwen2_5_7b.yaml](main_qwen2_5_7b.yaml)

| Experiment ID | D | Backbone / head LR | Effective batch per device | CPR | Gradient checkpointing |
| --- | ---: | --- | ---: | --- | --- |
| `ntp_cola` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_mrpc` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_rte` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_wnli` | 0 | 0.0005 / N/A | 16 | Disabled | Enabled |
| `mtp_math500` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_gsm8k` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_cola` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_mrpc` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_rte` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_wnli` | 3 | 0.0005 / 0.0025 | 16 | Disabled | Enabled |
| `dual_math500` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_gsm8k` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_cola` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_mrpc` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_rte` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_wnli` | 3 | 0.0005 / 0.0025 | 16 | Enabled (cache) | Disabled |

## main_llama3_8b

Llama-3-8B — [main_llama3_8b.yaml](main_llama3_8b.yaml)

| Experiment ID | D | Backbone / head LR | Effective batch per device | CPR | Gradient checkpointing |
| --- | ---: | --- | ---: | --- | --- |
| `ntp_cola` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_mrpc` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_rte` | 0 | 0.0002 / N/A | 16 | Disabled | Enabled |
| `ntp_wnli` | 0 | 0.0005 / N/A | 16 | Disabled | Enabled |
| `mtp_math500` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_gsm8k` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_cola` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_mrpc` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_rte` | 3 | 0.0002 / 0.001 | 16 | Disabled | Enabled |
| `mtp_wnli` | 3 | 0.0005 / 0.0025 | 16 | Disabled | Enabled |
| `dual_math500` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_gsm8k` | 3 | 0.0002 / 0.002 | 16 | Enabled (cache) | Disabled |
| `dual_cola` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_mrpc` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_rte` | 3 | 0.0002 / 0.001 | 16 | Enabled (cache) | Disabled |
| `dual_wnli` | 3 | 0.0005 / 0.0025 | 16 | Enabled (cache) | Disabled |
