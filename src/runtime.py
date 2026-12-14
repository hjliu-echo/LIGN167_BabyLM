"""Shared numerics for training and evaluation."""

from contextlib import nullcontext

import torch


def amp_context(device, precision):
    if precision == "fp32":
        return nullcontext()
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16 if precision == "bf16" else torch.float16,
    )


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
