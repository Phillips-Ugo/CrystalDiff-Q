"""Check V6 training status with loss component tracking."""
import torch
from pathlib import Path

ckpt_path = Path("results/diffusion_v6_high_property_loss/latest_checkpoint.pt")

if ckpt_path.exists():
    ckpt = torch.load(ckpt_path, map_location='cpu')
    
    print("=" * 70)
    print("V6 TRAINING STATUS (High Property Loss Weight = 1.0)")
    print("=" * 70)
    
    epoch = ckpt.get("epoch", 0)
    train_metrics = ckpt.get("train_metrics", {})
    val_metrics = ckpt.get("val_metrics", {})
    
    print(f"\nProgress:")
    print(f"  Epoch: {epoch}/200")
    print(f"  Completion: {epoch/200*100:.1f}%")
    
    print(f"\nTraining Metrics:")
    print(f"  Total Loss: {train_metrics.get('loss', 0):.6f}")
    print(f"  Noise Loss: {train_metrics.get('noise_loss', 0):.6f}")
    print(f"  Property Loss: {train_metrics.get('property_loss', 0):.6f}")
    print(f"  Property Loss Batches: {train_metrics.get('property_loss_count', 0)}")
    
    print(f"\nValidation Metrics:")
    print(f"  Total Loss: {val_metrics.get('loss', 0):.6f}")
    print(f"  Noise Loss: {val_metrics.get('noise_loss', 0):.6f}")
    print(f"  Property Loss: {val_metrics.get('property_loss', 0):.6f}")
    print(f"  Property Loss Batches: {val_metrics.get('property_loss_count', 0)}")
    
    best_val_loss = ckpt.get("best_val_loss", float('inf'))
    print(f"\nBest Validation Loss: {best_val_loss:.6f}")
    
    # Check if property loss is decreasing
    if train_metrics.get('property_loss', 0) > 0:
        print(f"\n[OK] Property loss is being computed: {train_metrics.get('property_loss', 0):.6f}")
    else:
        print(f"\n[!] WARNING: Property loss is 0 - may not be computed correctly")
    
    print("\n" + "=" * 70)
else:
    print("Checkpoint not found. Training may not have started yet.")
