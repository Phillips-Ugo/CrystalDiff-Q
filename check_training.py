import torch
from pathlib import Path
checkpoint_path = Path("results/predictor/latest_checkpoint.pt")
if checkpoint_path.exists():
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    print(f"Epoch: {ckpt['epoch']}")
    print(f"Train Loss: {ckpt['train_metrics']['loss']:.6f}")
    print(f"Val Loss: {ckpt['val_metrics']['loss']:.6f}")
    print("\nTrain Metrics:")
    for k, v in ckpt['train_metrics'].items():
        if k != 'loss':
            print(f"  {k}: {v:.6f}")
    print("\nVal Metrics:")
    for k, v in ckpt['val_metrics'].items():
        if k != 'loss':
            print(f"  {k}: {v:.6f}")
    # Check if best checkpoint exists
    best_path = Path("results/predictor/best_checkpoint.pt")
    if best_path.exists():
        best_ckpt = torch.load(best_path, map_location="cpu")
        print(f"\nBest Model (Epoch {best_ckpt['epoch']}):")
        print(f"  Val Loss: {best_ckpt['val_metrics']['loss']:.6f}")
else:
    print("No checkpoint found yet. Training may still be initializing...")