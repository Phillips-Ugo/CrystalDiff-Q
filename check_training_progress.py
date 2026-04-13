"""Check training progress for diffusion model."""
import torch
from pathlib import Path

checkpoint_path = Path("results/diffusion_v2/latest_checkpoint.pt")
best_checkpoint_path = Path("results/diffusion_v2/best_checkpoint.pt")

if checkpoint_path.exists():
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    print("=" * 60)
    print("DIFFUSION MODEL TRAINING PROGRESS")
    print("=" * 60)
    print(f"Current Epoch: {ckpt['epoch']}")
    print(f"Train Loss: {ckpt['train_metrics']['loss']:.6f}")
    print(f"Val Loss: {ckpt['val_metrics']['loss']:.6f}")
        
    if best_checkpoint_path.exists():
        best_ckpt = torch.load(best_checkpoint_path, map_location="cpu")
        print(f"\nBest Model (Epoch {best_ckpt['epoch']}):")
        print(f"  Val Loss: {best_ckpt['val_metrics']['loss']:.6f}")
    
    config = ckpt.get('config', {})
    training_config = config.get('training', {})
    num_epochs = training_config.get('num_epochs', 200)
    progress = (ckpt['epoch'] / num_epochs) * 100
    print(f"\nProgress: {progress:.1f}% ({ckpt['epoch']}/{num_epochs} epochs)")
    print("=" * 60)
else:
    print("Training in progress - checkpoints will appear after first epoch completes")
    print("(First epoch typically takes several minutes on CPU)")   