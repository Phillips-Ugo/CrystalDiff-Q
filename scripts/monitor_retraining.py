"""Monitor diffusion model retraining progress."""
import sys
from pathlib import Path
import json
import time

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def monitor_training(output_dir: str = "results/diffusion_v3"):
    """Monitor training progress."""
    output_path = Path(output_dir)
    
    print("=" * 70)
    print("DIFFUSION MODEL RETRAINING MONITOR")
    print("=" * 70)
    print(f"\nMonitoring: {output_path}")
    print(f"Model architecture: Fixed (no LayerNorm in property_projection)")
    print("\nPress Ctrl+C to stop monitoring\n")
    
    last_epoch = -1
    
    try:
        while True:
            # Check for checkpoint files
            checkpoint_files = list(output_path.glob("checkpoint_epoch_*.pt"))
            best_checkpoint = output_path / "best_checkpoint.pt"
            
            if checkpoint_files:
                # Get latest checkpoint
                latest_checkpoint = max(checkpoint_files, key=lambda p: int(p.stem.split("_")[-1]))
                epoch_num = int(latest_checkpoint.stem.split("_")[-1])
                
                if epoch_num > last_epoch:
                    # Load checkpoint to get metrics
                    try:
                        import torch
                        checkpoint = torch.load(latest_checkpoint, map_location='cpu')
                        
                        train_metrics = checkpoint.get('train_metrics', {})
                        val_metrics = checkpoint.get('val_metrics', {})
                        epoch = checkpoint.get('epoch', epoch_num)
                        
                        print(f"\n[Epoch {epoch}]")
                        print(f"  Train Loss: {train_metrics.get('loss', 'N/A'):.6f}")
                        print(f"  Val Loss: {val_metrics.get('loss', 'N/A'):.6f}")
                        
                        last_epoch = epoch_num
                    except Exception as e:
                        print(f"  Could not load checkpoint: {e}")
            
            # Check for training log
            log_file = output_path / "training_log.json"
            if log_file.exists():
                try:
                    with open(log_file, 'r') as f:
                        log_data = json.load(f)
                    
                    if isinstance(log_data, list) and len(log_data) > 0:
                        latest = log_data[-1]
                        print(f"\n[Latest Log Entry]")
                        print(f"  Epoch: {latest.get('epoch', 'N/A')}")
                        print(f"  Train Loss: {latest.get('train_loss', 'N/A'):.6f}")
                        print(f"  Val Loss: {latest.get('val_loss', 'N/A'):.6f}")
                except Exception as e:
                    pass
            
            # Check if best checkpoint exists
            if best_checkpoint.exists():
                try:
                    import torch
                    checkpoint = torch.load(best_checkpoint, map_location='cpu')
                    epoch = checkpoint.get('epoch', 'N/A')
                    val_loss = checkpoint.get('val_metrics', {}).get('loss', 'N/A')
                    print(f"\n[Best Checkpoint]")
                    print(f"  Epoch: {epoch}")
                    print(f"  Val Loss: {val_loss:.6f}")
                except:
                    pass
            
            time.sleep(10)  # Check every 10 seconds
            
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Monitor diffusion model training")
    parser.add_argument("--output-dir", type=str, default="results/diffusion_v3",
                       help="Output directory to monitor")
    args = parser.parse_args()
    
    monitor_training(args.output_dir)
