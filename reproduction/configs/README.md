# Paper configurations

The [catalog](final/README.md) lists the final configurations for the math reasoning and GLUE experiments. Each YAML shares common defaults and lists experiment-specific changes; use `scripts/configuration.py show` to see complete settings.

- [Evaluation protocols](EVALUATION.md)
- [Training and evaluation commands](../../docs/PAPER_REPRODUCTION.md)

`protocols.yaml` sets the evaluation temperature and generation budgets. Training and evaluation are executed through the repository's `scripts/` directory.

Math evaluation has a 2048-new-token limit per question. GLUE uses 16 new tokens per question, excluding the prompt. The task selects these settings for both catalog and exported configurations.
