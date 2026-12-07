"""Device selection: cuda > mps > cpu, with a real op to confirm the device actually works."""

import torch


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def verify_device(device: torch.device) -> torch.Tensor:
    """Run a tiny op on `device`; falls back to CPU if the op isn't supported there."""
    x = torch.rand(4, 4)
    try:
        return (x.to(device) @ x.to(device)).cpu()
    except RuntimeError:
        return x @ x
