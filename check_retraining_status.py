"""Quick check of retraining status."""
import sys
from pathlib import Path
import time

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def check_status():
    """Check training status."""
    output_dir = Path("results/diffusion_v3")
    
    print("=" * 70)
    print("RETRAINING STATUS CHECK")
    print("=" * 70)
    
    if not output_dir.exists():
        print("\n[INFO] Training directory not created yet.")
        print("Training may still be initializing...")
        return
    
    # Check for checkpoints
    checkpoints = list(output_dir.glob("checkpoint_epoch_*.pt"))
    best_checkpoint = output_dir / "best_checkpoint.pt"
    
    print(f"\nOutput directory: {output_dir}")
    print(f"Checkpoints found: {len(checkpoints)}")
    
    if checkpoints:
        latest = max(checkpoints, key=lambda p: int(p.stem.split("_")[-1]))
        epoch = int(latest.stem.split("_")[-1])
        size_mb = latest.stat().st_size / (1024 * 1024)
        mod_time = time.ctime(latest.stat().st_mtime)
        
        print(f"\nLatest checkpoint:")
        print(f"  Epoch: {epoch}")
        print(f"  File: {latest.name}")
        print(f"  Size: {size_mb:.2f} MB")
        print(f"  Modified: {mod_time}")
        
        # Try to load and show metrics
        try:
            import torch
            checkpoint = torch.load(latest, map_location='cpu')
            train_loss = checkpoint.get('train_metrics', {}).get('loss', 'N/A')
            val_loss = checkpoint.get('val_metrics', {}).get('loss', 'N/A')
            
            print(f"\nMetrics:")
            print(f"  Train Loss: {train_loss:.6f}" if isinstance(train_loss, float) else f"  Train Loss: {train_loss}")
            print(f"  Val Loss: {val_loss:.6f}" if isinstance(val_loss, float) else f"  Val Loss: {val_loss}")
        except Exception as e:
            print(f"\nCould not load checkpoint metrics: {e}")
    
    if best_checkpoint.exists():
        size_mb = best_checkpoint.stat().st_size / (1024 * 1024)
        mod_time = time.ctime(best_checkpoint.stat().st_mtime)
        print(f"\nBest checkpoint:")
        print(f"  File: {best_checkpoint.name}")
        print(f"  Size: {size_mb:.2f} MB")
        print(f"  Modified: {mod_time}")
    
    # Check for log file
    log_file = output_dir / "training_log.json"
    if log_file.exists():
        try:
            import json
            with open(log_file, 'r') as f:
                log_data = json.load(f)
            if isinstance(log_data, list) and len(log_data) > 0:
                print(f"\nTraining log entries: {len(log_data)}")
                latest_log = log_data[-1]
                print(f"  Latest epoch: {latest_log.get('epoch', 'N/A')}")
        except:
            pass
    
    print("\n" + "=" * 70)
    print("To monitor continuously, run:")
    print("  python scripts/monitor_retraining.py --output-dir results/diffusion_v3")
    print("=" * 70)

if __name__ == "__main__":
    check_status()
