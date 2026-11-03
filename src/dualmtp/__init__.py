"""Dual-MTP training, evaluation and causal prefix reuse."""
from importlib import import_module

__all__ = ["DualMTPHead", "DualMTPModel", "compute_score"]


def __getattr__(name):
    modules = {"DualMTPHead": "dualmtp.models.modules",
               "DualMTPModel": "dualmtp.models.model",
               "compute_score": "dualmtp.rewards"}
    if name not in modules:
        raise AttributeError(name)
    value = getattr(import_module(modules[name]), name)
    globals()[name] = value
    return value
