"""Separate v6 monitor costs while retaining inclusive v5 training time."""
from contextlib import contextmanager
import time

import torch


def finish_phase():
    """Synchronize the sole worker device and start a fresh memory interval."""
    if not torch.cuda.is_available():
        return 0
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    return peak


@contextmanager
def monitor(metrics):
    metrics["training_peak_gpu_bytes"] = finish_phase()
    start = time.monotonic()
    yield
    metrics["monitor_peak_gpu_bytes"] = finish_phase()
    metrics["monitor_seconds"] = time.monotonic() - start
