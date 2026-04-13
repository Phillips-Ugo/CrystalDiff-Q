"""Check detailed epoch information."""
import torch

ckpt = torch.load('results/diffusion_v2/latest_checkpoint.pt', map_location='cpu')
print(f"Epoch: {ckpt['epoch']}")
print(f"Train Loss: {ckpt['train_metrics']['loss']:.6f}")
print(f"Val Loss: {ckpt['val_metrics']['loss']:.6f}")
print(f"Patience Counter: {ckpt.get('patience_counter', 'N/A')}")
print(f"Best Val Loss: {ckpt.get('best_val_loss', 'N/A')}")
