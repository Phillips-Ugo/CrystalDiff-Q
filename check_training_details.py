"""Check detailed training progress."""
import sys
from pathlib import Path
import torch
import time
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def check_training_details():
    """Check detailed training progress."""
    output_dir = Path("results/diffusion_v3")
    
    print("=" * 70)
    print("DETAILED TRAINING STATUS")
    print("=" * 70)
    
    if not output_dir.exists():
        print("\n[ERROR] Training directory not found!")
        return
    
    # Check latest checkpoint
    latest_checkpoint = output_dir / "latest_checkpoint.pt"
    best_checkpoint = output_dir / "best_checkpoint.pt"
    
    if latest_checkpoint.exists():
        try:
            checkpoint = torch.load(latest_checkpoint, map_location='cpu')
            
            epoch = checkpoint.get('epoch', 'N/A')
            train_metrics = checkpoint.get('train_metrics', {})
            val_metrics = checkpoint.get('val_metrics', {})
            
            train_loss = train_metrics.get('loss', 'N/A')
            val_loss = val_metrics.get('loss', 'N/A')
            
            # Get file modification time
            mod_time = datetime.fromtimestamp(latest_checkpoint.stat().st_mtime)
            time_ago = datetime.now() - mod_time
            minutes_ago = int(time_ago.total_seconds() / 60)
            
            print(f"\n[LATEST CHECKPOINT]")
            print(f"  Epoch: {epoch}")
            print(f"  Train Loss: {train_loss:.6f}" if isinstance(train_loss, float) else f"  Train Loss: {train_loss}")
            print(f"  Val Loss: {val_loss:.6f}" if isinstance(val_loss, float) else f"  Val Loss: {val_loss}")
            print(f"  Last Updated: {mod_time.strftime('%Y-%m-%d %H:%M:%S')} ({minutes_ago} minutes ago)")
            
            # Calculate progress
            if isinstance(epoch, int):
                total_epochs = 200
                progress = (epoch / total_epochs) * 100
                remaining = total_epochs - epoch
                print(f"  Progress: {epoch}/{total_epochs} epochs ({progress:.1f}%)")
                print(f"  Remaining: {remaining} epochs")
                
                # Estimate time remaining (assuming ~1.7 min per epoch)
                if minutes_ago < 5:  # Training is active
                    est_minutes = remaining * 1.7
                    est_hours = est_minutes / 60
                    print(f"  Estimated Time Remaining: ~{est_hours:.1f} hours")
            
        except Exception as e:
            print(f"\n[ERROR] Could not load latest checkpoint: {e}")
    
    if best_checkpoint.exists():
        try:
            checkpoint = torch.load(best_checkpoint, map_location='cpu')
            
            epoch = checkpoint.get('epoch', 'N/A')
            val_metrics = checkpoint.get('val_metrics', {})
            val_loss = val_metrics.get('loss', 'N/A')
            
            mod_time = datetime.fromtimestamp(best_checkpoint.stat().st_mtime)
            
            print(f"\n[BEST CHECKPOINT]")
            print(f"  Epoch: {epoch}")
            print(f"  Val Loss: {val_loss:.6f}" if isinstance(val_loss, float) else f"  Val Loss: {val_loss}")
            print(f"  Last Updated: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
            
        except Exception as e:
            print(f"\n[ERROR] Could not load best checkpoint: {e}")
    
    # Check for training process
    import subprocess
    try:
        result = subprocess.run(
            ['powershell', '-Command', 
             'Get-Process python -ErrorAction SilentlyContinue | Where-Object {$_.Path -like "*python*"} | Measure-Object | Select-Object -ExpandProperty Count'],
            capture_output=True, text=True, timeout=5
        )
        process_count = int(result.stdout.strip()) if result.stdout.strip().isdigit() else 0
        
        if process_count > 0:
            print(f"\n[PROCESS STATUS]")
            print(f"  Python processes running: {process_count}")
            print(f"  Training: ACTIVE")
        else:
            print(f"\n[PROCESS STATUS]")
            print(f"  Python processes running: 0")
            print(f"  Training: NOT RUNNING (may have completed or stopped)")
    except:
        pass
    
    # Check for any log files
    log_files = list(output_dir.glob("*.json")) + list(output_dir.glob("*.log"))
    if log_files:
        print(f"\n[LOG FILES]")
        for log_file in log_files[:5]:  # Show first 5
            mod_time = datetime.fromtimestamp(log_file.stat().st_mtime)
            print(f"  {log_file.name}: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("\n" + "=" * 70)
    print("Training is progressing. Check again later for updates.")
    print("=" * 70)

if __name__ == "__main__":
    check_training_details()
