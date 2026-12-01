"""Run the frozen v3c trainer with saved activations offloaded for specified stages."""
from __future__ import annotations

from functools import wraps
from pathlib import Path
import sys

import yaml

import v3c_repro_instrument


def contiguous_strides(shape):
    strides = []
    stride = 1
    for size in reversed(shape):
        strides.append(stride)
        stride *= max(size, 1)
    return tuple(reversed(strides))


def offload_context(model):
    import torch

    persistent = {parameter.untyped_storage().data_ptr() for parameter in model.parameters()}

    def pack(tensor):
        # Keep attention masks and other views on-device when copying would alter their layout.
        can_offload = (
            tensor.is_cuda and tensor.layout == torch.strided and tensor.storage_offset() == 0
            and tensor.numel() * tensor.element_size() >= 1024 * 1024
            and tensor.stride() == contiguous_strides(tensor.shape)
            and tensor.untyped_storage().data_ptr() not in persistent
        )
        if not can_offload:
            return None, tensor.detach()
        copied = torch.empty_like(tensor, device="cpu", pin_memory=True)
        copied.copy_(tensor, non_blocking=True)
        return tensor.device, copied

    def unpack(packed):
        device, tensor = packed
        return tensor if device is None else tensor.to(device, non_blocking=True)

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)


def main():
    reference = Path(sys.argv[1]).resolve()
    config = Path(sys.argv[sys.argv.index("--config") + 1])
    stages = set(yaml.safe_load(config.read_text())["reproduction"]["cpu_offload_stages"])
    sys.path.insert(0, str(reference))

    from baselines.basic_baselines.ce_opsd_replay.method import CeOpsdReplayMethod

    original = CeOpsdReplayMethod.train_on_segment

    @wraps(original)
    def train_on_segment(method, *, segment, **kwargs):
        if segment.segment_id + 1 not in stages:
            return original(method, segment=segment, **kwargs)
        print(f"Saving autograd tensors on CPU for stage {segment.segment_id + 1}", flush=True)
        with offload_context(kwargs["model"].model):
            result = original(method, segment=segment, **kwargs)
        result["saved_tensor_device"] = "cpu"
        return result

    CeOpsdReplayMethod.train_on_segment = train_on_segment
    v3c_repro_instrument.main()


if __name__ == "__main__":
    main()
