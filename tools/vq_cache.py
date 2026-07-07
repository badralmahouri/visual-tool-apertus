"""Process-shared IBQ vision-tokenizer cache for Apertus tools.

Every image-returning tool (zoom-in, line drawing, rotate/flip) encodes its
output through the same Emu3.5 IBQ tokenizer. Loading it is expensive (~GB of
weights), so this module loads each (path, device) pair ONCE and shares the
instance across every tool in the process — instead of each tool, or worse each
tool instance, loading its own copy.
"""

import logging
import os
import threading
from typing import Any

import torch

from inference.vision import load_vq_model

logger = logging.getLogger(__name__)

_VQ_MODELS: dict[tuple[str, str], Any] = {}
_VQ_MODELS_LOCK = threading.Lock()


def resolve_vq_device(vq_device: str, tool_name: str = "tool") -> str:
    """Resolve a configured vq_device to a concrete device, failing loudly if a
    GPU was requested but CUDA is not visible in this (Ray) worker."""
    if vq_device == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        raise RuntimeError(
            f"{tool_name} requires a GPU, but CUDA is not visible in this worker. "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}"
        )
    if vq_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Configured vq_device={vq_device}, but CUDA is not visible in this worker. "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}"
        )
    if vq_device == "cpu":
        raise RuntimeError(f"{tool_name} is configured for CPU, but this run requires GPU.")
    return vq_device


def get_vq_model(vq_model_path: str, device: str):
    """Return the process-shared IBQ model for (path, device), loading once."""
    key = (vq_model_path, device)
    vq_model = _VQ_MODELS.get(key)
    if vq_model is None:
        with _VQ_MODELS_LOCK:
            vq_model = _VQ_MODELS.get(key)
            if vq_model is None:
                msg = (
                    f"Loading IBQ vision tokenizer on {device}; "
                    f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}"
                )
                print(msg, flush=True)
                logger.warning(msg)
                vq_model = load_vq_model(vq_model_path, device=device)
                _VQ_MODELS[key] = vq_model
    return vq_model
