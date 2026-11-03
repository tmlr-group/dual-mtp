"""Every public symbol imports cleanly (catches moved/broken modules)."""

import importlib

PUBLIC = {
    "dualmtp": ["DualMTPModel", "DualMTPHead", "compute_score"],
    "dualmtp.models": ["DualMTPModel", "DualMTPHead"],
    "dualmtp.models.model": ["DualMTPModel", "set_seed", "language_backbone", "lm_head"],
    "dualmtp.models.cpr": ["_packed_flex_cpr"],
    "dualmtp.models.qwen2": ["qwen2_packed_flex_cpr"],
    "dualmtp.models.llama": ["llama_packed_flex_cpr"],
    "dualmtp.models.modules": ["DualMTPHead"],
    "dualmtp.train_mtp": ["MTPTrainer", "_compute_cpr_reused_head_losses"],
    "dualmtp.settings": ["normalize_cpr_settings", "uses_dual_objective", "ablation_mode_for"],
    "dualmtp.eval_math": ["MathGenerationModel"],
    "dualmtp.eval_glue": ["GLUEGenerationModel"],
    "dualmtp.generation": ["GenerationModel"],
    "dualmtp.evaluation_runtime": ["default_device", "synchronize", "empty_cache", "setup_logging"],
    "dualmtp.rewards": ["SCORING_PROTOCOL", "compute_score", "extract_final_answer", "score_answer"],
    "dualmtp.utils": ["to_namespace"],
}


def test_public_symbols_import():
    for mod, names in PUBLIC.items():
        m = importlib.import_module(mod)
        for n in names:
            assert hasattr(m, n), f"{mod}.{n} missing"
