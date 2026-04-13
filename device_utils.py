"""
Device selection: CUDA (NVIDIA) > DirectML (Adreno/AMD/Intel on Windows) > CPU.
Use DirectML for Qualcomm Adreno / Snapdragon X Elite GPU on Windows.
Install: pip install torch-directml
"""

import torch


def get_device(prefer: str = None):
    """
    Return the best available device for PyTorch.
    prefer: "cuda" | "dml" | "cpu" | None (auto: cuda > dml > cpu).
    """
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if prefer == "dml":
        try:
            import torch_directml
            return torch_directml.device()
        except Exception:
            return torch.device("cpu")
    # Auto
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_directml
        return torch_directml.device()
    except Exception:
        pass
    return torch.device("cpu")


def get_device_from_args(args_device: str = None):
    """Use script --device if set, else auto (cuda > dml > cpu)."""
    if args_device is not None and args_device.strip():
        return get_device(prefer=args_device.strip().lower())
    return get_device(prefer=None)
