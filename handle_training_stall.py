"""Handle training stall - check if early stopping triggered or if truly stuck."""
import torch
from pathlib import Path

checkpoint_path = Path("results/diffusion_v3_fixed/latest_checkpoint.pt")
best_checkpoint_path = Path("results/diffusion_v3_fixed/best_checkpoint.pt")

if checkpoint_path.exists():
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    epoch = checkpoint.get('epoch', 'N/A')
    best_val_loss = checkpoint.get('best_val_loss', float('inf'))
    current_val_loss = checkpoint.get('val_metrics', {}).get('loss', float('inf'))
    patience_counter = checkpoint.get('patience_counter', 0)
    early_stopping_patience = 20  # From config
    
    print("=" * 70)
    print("TRAINING STALL ANALYSIS")
    print("=" * 70)
    print(f"\nCurrent Status:")
    print(f"  Epoch: {epoch}")
    print(f"  Current Val Loss: {current_val_loss:.6f}")
    print(f"  Best Val Loss: {best_val_loss:.6f}")
    print(f"  Patience Counter: {patience_counter}/{early_stopping_patience}")
    
    if best_checkpoint_path.exists():
        best_ckpt = torch.load(best_checkpoint_path, map_location='cpu')
        best_epoch = best_ckpt.get('epoch', 'N/A')
        best_val = best_ckpt.get('val_metrics', {}).get('loss', 'N/A')
        print(f"\nBest Checkpoint:")
        print(f"  Epoch: {best_epoch}")
        print(f"  Val Loss: {best_val:.6f}")
        
        epochs_since_best = epoch - best_epoch if isinstance(epoch, int) and isinstance(best_epoch, int) else 'N/A'
        print(f"  Epochs since best: {epochs_since_best}")
    
    print(f"\nAnalysis:")
    if isinstance(patience_counter, int) and patience_counter >= early_stopping_patience:
        print(f"  [EARLY STOPPING] Patience counter ({patience_counter}) >= patience ({early_stopping_patience})")
        print(f"  Training likely stopped due to early stopping")
        print(f"  Best model is at epoch {best_epoch if best_checkpoint_path.exists() else 'N/A'}")
    elif current_val_loss > best_val_loss:
        print(f"  [NO IMPROVEMENT] Current val loss ({current_val_loss:.6f}) > best ({best_val_loss:.6f})")
        print(f"  Validation loss hasn't improved")
    else:
        print(f"  [STUCK] Training appears to be stuck")
        print(f"  Checkpoint hasn't updated in ~4 hours")
    
    print("\n" + "=" * 70)
    print("RECOMMENDATION:")
    if isinstance(patience_counter, int) and patience_counter >= early_stopping_patience:
        print("  Use the best checkpoint - training stopped due to early stopping")
        print(f"  Best checkpoint: results/diffusion_v3_fixed/best_checkpoint.pt")
    else:
        print("  Training appears stuck. Options:")
        print("  1. Use current best checkpoint (epoch 27)")
        print("  2. Restart training from latest checkpoint")
        print("  3. Investigate why training stalled")
    print("=" * 70)
