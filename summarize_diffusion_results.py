import torch
from pathlib import Path

print("=" * 60)
print("Diffusion Model Training - Final Results")
print("=" * 60)

best_path = Path("results/diffusion/best_checkpoint.pt")
latest_path = Path("results/diffusion/latest_checkpoint.pt")

if best_path.exists() and latest_path.exists():
    best = torch.load(best_path, map_location="cpu")
    latest = torch.load(latest_path, map_location="cpu")
    
    print(f"\nBest Model: Epoch {best['epoch']}")
    print(f"  Validation Loss: {best['val_metrics']['loss']:.6f}")
    
    print(f"\nFinal Training State: Epoch {latest['epoch']}")
    print(f"  Train Loss: {latest['train_metrics']['loss']:.6f}")
    print(f"  Val Loss: {latest['val_metrics']['loss']:.6f}")
    
    print(f"\nTraining Progress:")
    print(f"  Total Epochs: {latest['epoch']}")
    print(f"  Best Epoch: {best['epoch']}")
    print(f"  Loss Reduction: {((best['val_metrics']['loss'] - latest['val_metrics']['loss']) / best['val_metrics']['loss'] * 100):.2f}% from best")
    
    print("\n" + "=" * 60)
    print("Training Complete! Model ready for generation.")
    print("=" * 60)
else:
    print("Checkpoints not found!")
