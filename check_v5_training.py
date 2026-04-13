"""Check training progress for V5 model with property loss."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent))

def check_training():
    """Check V5 training status."""
    output_dir = Path("results/diffusion_v5_property_loss")
    
    print("=" * 70)
    print("V5 TRAINING STATUS (Property Prediction Loss)")
    print("=" * 70)
    
    if not output_dir.exists():
        print(f"Output directory does not exist: {output_dir}")
        print("Training may not have started yet.")
        return
    
    latest_checkpoint = output_dir / "latest_checkpoint.pt"
    best_checkpoint = output_dir / "best_checkpoint.pt"
    
    if latest_checkpoint.exists():
        print(f"\n[OK] Latest checkpoint found: {latest_checkpoint}")
        checkpoint = torch.load(latest_checkpoint, map_location='cpu')
        
        epoch = checkpoint.get("epoch", 0)
        train_loss = checkpoint.get("train_metrics", {}).get("loss", 0.0)
        val_loss = checkpoint.get("val_metrics", {}).get("loss", 0.0)
        best_val_loss = checkpoint.get("best_val_loss", float('inf'))
        
        print(f"\nTraining Progress:")
        print(f"  Epoch: {epoch}")
        print(f"  Train Loss: {train_loss:.6f}")
        print(f"  Val Loss: {val_loss:.6f}")
        print(f"  Best Val Loss: {best_val_loss:.6f}")
        
        config = checkpoint.get("config", {})
        property_loss_weight = config.get("training", {}).get("property_loss_weight", 0.1)
        print(f"\nConfiguration:")
        print(f"  Property Loss Weight: {property_loss_weight}")
        print(f"  Use Property Condition: {config.get('training', {}).get('use_property_condition', True)}")
        
    else:
        print(f"\n[!] Latest checkpoint not found yet")
        print("Training may be starting...")
    
    if best_checkpoint.exists():
        print(f"\n[OK] Best checkpoint found: {best_checkpoint}")
        best_ckpt = torch.load(best_checkpoint, map_location='cpu')
        best_epoch = best_ckpt.get("epoch", 0)
        best_val = best_ckpt.get("val_metrics", {}).get("loss", 0.0)
        print(f"  Best Epoch: {best_epoch}")
        print(f"  Best Val Loss: {best_val:.6f}")
    
    print("\n" + "=" * 70)
    print("KEY IMPROVEMENT: Property prediction loss added to training")
    print("This should help the model learn property conditioning!")
    print("=" * 70)

if __name__ == "__main__":
    check_training()
