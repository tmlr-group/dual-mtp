"""Device operations and logging shared by evaluation tasks."""

import logging

import torch

try:
    import torch_npu  # noqa: F401 - registers the NPU backend
    TORCH_NPU_AVAILABLE = True
except ImportError:
    TORCH_NPU_AVAILABLE = False


def _is_npu():
    return TORCH_NPU_AVAILABLE and hasattr(torch, 'npu') and torch.npu.is_available()


def default_device(device_id=None):
    index = 0 if device_id is None else device_id
    if _is_npu():
        return f'npu:{index}'
    if torch.cuda.is_available():
        return f'cuda:{index}'
    return 'cpu'


def synchronize():
    if _is_npu():
        torch.npu.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()


def empty_cache():
    if _is_npu():
        torch.npu.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def setup_logging(name, log_file, level='INFO'):
    """Replace this task's handlers, closing the previous log file."""
    logger = logging.getLogger(name)
    logger.setLevel(level.upper())
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    formatter = logging.Formatter('%(asctime)s | %(levelname)s | %(message)s')
    for handler in (logging.FileHandler(log_file, encoding='utf-8'), logging.StreamHandler()):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger
