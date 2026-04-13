"""Check fixed architecture checkpoint."""
import torch
from pathlib import Path

checkpoint_path = Path("results/diffusion_v3_fixed/best_checkpoint.pt")
if checkpoint_path.exists():
    c = torch.load(checkpoint_path, map_location='cpu')
    print("Fixed Architecture Best Checkpoint:")
    print(f"  Epoch: {c.get('epoch', 'N/A')}")
    print(f"  Val Loss: {c.get('val_metrics', {}).get('loss', 'N/A'):.6f}")
    train_loss = c.get('train_metrics', {}).get('loss', 'N/A')
    if isinstance(train_loss, float):
        print(f"  Train Loss: {train_loss:.6f}")
    else:
        print(f"  Train Loss: {train_loss}")
else:
    print("Fixed checkpoint not found")