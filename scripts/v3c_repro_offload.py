"""Run the frozen v3c trainer with saved activations offloaded for specified stages."""
from __future__ import annotations

from functools import wraps
from pathlib import Path
import sys

import yaml

import v3c_repro_instrument


def main():
    reference = Path(sys.argv[1]).resolve()
    config = Path(sys.argv[sys.argv.index("--config") + 1])
    stages = set(yaml.safe_load(config.read_text())["reproduction"]["cpu_offload_stages"])
    sys.path.insert(0, str(reference))

    import torch
    from baselines.basic_baselines.ce_opsd_replay.method import CeOpsdReplayMethod

    original = CeOpsdReplayMethod.train_on_segment

    @wraps(original)
    def train_on_segment(method, *, segment, **kwargs):
        if segment.segment_id + 1 not in stages:
            return original(method, segment=segment, **kwargs)
        print(f"Saving autograd tensors on CPU for stage {segment.segment_id + 1}", flush=True)
        with torch.autograd.graph.save_on_cpu(pin_memory=True):
            result = original(method, segment=segment, **kwargs)
        result["saved_tensor_device"] = "cpu"
        return result

    CeOpsdReplayMethod.train_on_segment = train_on_segment
    v3c_repro_instrument.main()


if __name__ == "__main__":
    main()
