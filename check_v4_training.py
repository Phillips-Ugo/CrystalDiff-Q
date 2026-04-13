"""Check v4 training status."""
import sys
from pathlib import Path
import torch
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

def check_v4_training():
    """Check v4 training progress."""
    output_dir = Path("results/diffusion_v4_fixed")
    
    print("=" * 70)
    print("V4 TRAINING STATUS (With All Fixes)")
    print("=" * 70)
    
    if not output_dir.exists():
        print("\n[INFO] Training directory not created yet.")
        print("Training may still be initializing...")
        return
    
    latest_checkpoint = output_dir / "latest_checkpoint.pt"
    best_checkpoint = output_dir / "best_checkpoint.pt"
    
    if latest_checkpoint.exists():
        try:
            checkpoint = torch.load(latest_checkpoint, map_location='cpu')
            epoch = checkpoint.get('epoch', 'N/A')
            train_loss = checkpoint.get('train_metrics', {}).get('loss', 'N/A')
            val_loss = checkpoint.get('val_metrics', {}).get('loss', 'N/A')
            mod_time = datetime.fromtimestamp(latest_checkpoint.stat().st_mtime)
            time_ago = datetime.now() - mod_time
            minutes_ago = int(time_ago.total_seconds() / 60)
            
            print(f"\n[LATEST CHECKPOINT]")
            print(f"  Epoch: {epoch}")
            print(f"  Train Loss: {train_loss:.6f}" if isinstance(train_loss, float) else f"  Train Loss: {train_loss}")
            print(f"  Val Loss: {val_loss:.6f}" if isinstance(val_loss, float) else f"  Val Loss: {val_loss}")
            print(f"  Last Updated: {mod_time.strftime('%Y-%m-%d %H:%M:%S')} ({minutes_ago} minutes ago)")
            
            if isinstance(epoch, int):
                total_epochs = 200
                progress = (epoch / total_epochs) * 100
                remaining = total_epochs - epoch
                print(f"  Progress: {epoch}/{total_epochs} epochs ({progress:.1f}%)")
                print(f"  Remaining: {remaining} epochs")
        except Exception as e:
            print(f"\n[ERROR] Could not load checkpoint: {e}")
    else:
        print("\n[INFO] No checkpoint found yet. Training is initializing...")
    
    if best_checkpoint.exists():
        try:
            checkpoint = torch.load(best_checkpoint, map_location='cpu')
            epoch = checkpoint.get('epoch', 'N/A')
            val_loss = checkpoint.get('val_metrics', {}).get('loss', 'N/A')
            mod_time = datetime.fromtimestamp(best_checkpoint.stat().st_mtime)
            print(f"\n[BEST CHECKPOINT]")
            print(f"  Epoch: {epoch}")
            print(f"  Val Loss: {val_loss:.6f}" if isinstance(val_loss, float) else f"  Val Loss: {val_loss}")
            print(f"  Last Updated: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
        except Exception as e:
            pass
    
    print("\n" + "=" * 70)
    print("Fixes Applied:")
    print("  - Sign-preserving normalization")
    print("  - Increased property weights (5x initial, 1.5x re-injection)")
    print("  - Fixed architecture (no LayerNorm)")
    print("=" * 70)

if __name__ == "__main__":
    check_v4_training()
