"""Training configuration shared by the CLI and Trainer."""
from collections.abc import Mapping


def uses_dual_objective(config):
    """True when the config trains both the full and masked Dual-MTP branches."""
    if config.get("head_num", 3) == 0:
        return False
    annealing = config.get("simulated_annealing", {}) or {}
    weights = config.get("loss_weights", {}) or {}
    return (float(annealing.get("initial_rate", 0.2)) != 0.0
            and float(weights.get("mask", 0.5)) != 0.0)


def infer_method(config):
    """Identify NTP, MTP or Dual-MTP from the configured objective."""
    if config.get("head_num", 3) == 0:
        return "ntp"
    return "dual" if uses_dual_objective(config) else "mtp"


def ablation_mode_for(ntp_only, initial_rate, mask_weight):
    """Mode precedence shared by main() and the early CPR resolution."""
    if ntp_only:
        return "ntp-only"
    if initial_rate == 0.0 or mask_weight == 0.0:
        return "full-only"  # StdMTP
    return "dual-mtp"  # DualMTP


def normalize_cpr_settings(config):
    """Resolve CPR defaults for the selected training objective."""
    raw = config.get("causal_prefix_reuse", {}) or {}
    if not isinstance(raw, Mapping):
        raise ValueError("causal_prefix_reuse must be a YAML mapping")

    bucket = raw.get("prefix_bucket_size", 1)
    if isinstance(bucket, bool) or not isinstance(bucket, int) or bucket < 1:
        raise ValueError("causal_prefix_reuse.prefix_bucket_size must be an integer >= 1")
    enabled = raw.get("enabled", uses_dual_objective(config))
    if not isinstance(enabled, bool):
        raise ValueError("causal_prefix_reuse.enabled must be true or false")
    backend = raw.get("backend", "cache")
    if backend not in {"cache", "flex"}:
        raise ValueError("causal_prefix_reuse.backend must be 'cache' or 'flex'")
    gradient_equivalence = raw.get("gradient_equivalence", "expectation")
    if gradient_equivalence not in {"pathwise", "expectation"}:
        raise ValueError(
            "causal_prefix_reuse.gradient_equivalence must be 'pathwise' or 'expectation'"
        )
    flex_block_size = raw.get("flex_block_size", 128)
    if (isinstance(flex_block_size, bool) or not isinstance(flex_block_size, int)
            or flex_block_size < 1):
        raise ValueError("causal_prefix_reuse.flex_block_size must be an integer >= 1")
    flex_packed_length_bucket = raw.get("flex_packed_length_bucket", 128)
    if (isinstance(flex_packed_length_bucket, bool)
            or not isinstance(flex_packed_length_bucket, int) or flex_packed_length_bucket < 1):
        raise ValueError(
            "causal_prefix_reuse.flex_packed_length_bucket must be an integer >= 1"
        )

    return {
        "enabled": enabled and uses_dual_objective(config),
        "prefix_bucket_size": bucket,
        "backend": backend,
        "gradient_equivalence": gradient_equivalence,
        "flex_block_size": flex_block_size,
        "flex_packed_length_bucket": flex_packed_length_bucket,
    }


