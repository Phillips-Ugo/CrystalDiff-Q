"""Check detailed training status for V5."""
import torch
from pathlib import Path
import time

ckpt_path = Path("results/diffusion_v5_property_loss/latest_checkpoint.pt")

if ckpt_path.exists():
    ckpt = torch.load(ckpt_path, map_location='cpu')
    
    print("=" * 70)
    print("V5 TRAINING DETAILED STATUS")
    print("=" * 70)
    
    epoch = ckpt.get("epoch", 0)
    total_epochs = ckpt.get("config", {}).get("training", {}).get("num_epochs", 200)
    patience = ckpt.get("config", {}).get("training", {}).get("early_stopping_patience", 20)
    patience_counter = ckpt.get("patience_counter", 0)
    
    print(f"\nProgress:")
    print(f"  Current Epoch: {epoch} / {total_epochs}")
    print(f"  Completion: {epoch/total_epochs*100:.1f}%")
    print(f"  Remaining: {total_epochs - epoch} epochs")
    
    print(f"\nEarly Stopping:")
    print(f"  Patience: {patience} epochs")
    print(f"  Patience Counter: {patience_counter} / {patience}")
    print(f"  Status: {'Early stopping triggered' if patience_counter >= patience else 'Training active'}")
    
    train_loss = ckpt.get("train_metrics", {}).get("loss", 0.0)
    val_loss = ckpt.get("val_metrics", {}).get("loss", 0.0)
    best_val_loss = ckpt.get("best_val_loss", float('inf'))
    
    print(f"\nLoss Metrics:")
    print(f"  Train Loss: {train_loss:.6f}")
    print(f"  Val Loss: {val_loss:.6f}")
    print(f"  Best Val Loss: {best_val_loss:.6f}")
    print(f"  Improvement: {best_val_loss - val_loss:.6f}")
    
    # Check checkpoint age
    mod_time = ckpt_path.stat().st_mtime
    age_minutes = (time.time() - mod_time) / 60
    print(f"\nCheckpoint Info:")
    print(f"  Last Updated: {time.ctime(mod_time)}")
    print(f"  Age: {age_minutes:.1f} minutes ago")
    
    if age_minutes > 30:
        print(f"\n[!] WARNING: Checkpoint hasn't been updated in {age_minutes:.1f} minutes")
        print("    Training may have stalled or completed")
    else:
        print(f"\n[OK] Training appears active (updated {age_minutes:.1f} min ago)")
    
    print("\n" + "=" * 70)
else:
    print("Checkpoint not found. Training may not have started.")
