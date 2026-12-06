import os

import torch


def device():
    requested = os.environ.get("FOCUSFUSE_DEVICE", "auto")
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    if requested == "auto":
        return next(name for name, ready in available.items() if ready)
    if not available.get(requested):
        raise ValueError(f"Requested device {requested!r} is unavailable.")
    return requested
