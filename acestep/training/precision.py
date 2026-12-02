"""Training precision selected from native accelerator capabilities."""

import torch

from acestep.gpu_config import cuda_supports_bfloat16


def select_compute_dtype(device_type: str) -> torch.dtype:
    """Keep native BF16 where supported and use FP16 on older CUDA GPUs."""
    if device_type == "cuda":
        return torch.bfloat16 if cuda_supports_bfloat16() else torch.float16
    if device_type == "xpu":
        return torch.bfloat16
    if device_type == "mps":
        return torch.float16
    return torch.float32


def select_fabric_precision(device_type: str) -> str:
    """Select the matching AMP plugin, including scaling for CUDA FP16."""
    if device_type in ("cuda", "xpu"):
        return "bf16-mixed" if select_compute_dtype(device_type) == torch.bfloat16 else "16-mixed"
    if device_type == "mps":
        return "16-mixed"
    return "32-true"


def select_parameter_dtype(device_type: str) -> torch.dtype:
    """Keep frozen T4 weights compact; trainable adapters are promoted separately."""
    if device_type == "cuda" and select_compute_dtype(device_type) == torch.float16:
        return torch.float16
    return torch.float32


def use_fused_adamw(device_type: str) -> bool:
    """Keep FP16 unscaling in Fabric so gradient clipping remains supported."""
    return device_type == "cuda" and select_fabric_precision(device_type) != "16-mixed"
