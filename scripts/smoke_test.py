"""Phase 1 environment smoke test: verifies torch/torchvision install and device selection."""

import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
import torchvision

from plantcare.utils.device import select_device, verify_device


def main() -> None:
    print(f"Python:       {platform.python_version()}")
    print(f"Torch:        {torch.__version__}")
    print(f"Torchvision:  {torchvision.__version__}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    device = select_device()
    print(f"Selected device: {device}")

    result = verify_device(device)
    assert result.shape == (4, 4), "device op returned unexpected shape"
    print(f"Tensor op on {device} succeeded, result shape: {result.shape}")


if __name__ == "__main__":
    main()
