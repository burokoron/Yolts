from __future__ import annotations

import sys

import torch


def main() -> int:
    print(f"torch {torch.__version__}")
    print(f"torch.version.cuda {torch.version.cuda}")

    cuda_available = torch.cuda.is_available()
    print(f"torch.cuda.is_available() {cuda_available}")
    print(f"torch.cuda.device_count() {torch.cuda.device_count()}")
    for index in range(torch.cuda.device_count()):
        print(f"cuda device {index}: {torch.cuda.get_device_name(index)}")

    if cuda_available:
        return 0

    print(
        "CUDA-enabled PyTorch is required for the local GPU quality gate",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
