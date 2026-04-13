"""Check V7 diffusion training (low-t property loss) status and run test generation."""
import torch
from pathlib import Path

ckpt_dir = Path("results/diffusion_v7_low_t_property_loss")
latest_path = ckpt_dir / "latest_checkpoint.pt"
best_path = ckpt_dir / "best_checkpoint.pt"

print("=" * 60)
print("V7 DIFFUSION TRAINING (property_loss_max_t=200)")
print("=" * 60)

if not ckpt_dir.exists():
    print(f"Directory not found: {ckpt_dir}")
    exit(1)

if best_path.exists():
    ckpt = torch.load(best_path, map_location="cpu")
    print(f"Best checkpoint: epoch {ckpt['epoch']}")
    vm = ckpt.get("val_metrics", {})
    print(f"  Val loss:    {vm.get('loss', 0):.6f}")
    print(f"  Noise loss: {vm.get('noise_loss', 0):.6f}")
    print(f"  Property:   {vm.get('property_loss', 0):.6f}")
    print(f"\nTest V7 with:")
    print(f"  python scripts/generate_candidates.py \\")
    print(f"    --predictor-checkpoint results/predictor/best_checkpoint.pt \\")
    print(f"    --diffusion-checkpoint results/diffusion_v7_low_t_property_loss/best_checkpoint.pt \\")
    print(f"    --target-value -1.5 --num-candidates 10 \\")
    print(f"    --output-dir results/test_v7_neg15")
elif latest_path.exists():
    ckpt = torch.load(latest_path, map_location="cpu")
    print(f"Latest: epoch {ckpt['epoch']} (best not found at {best_path})")
else:
    print("No checkpoints found in", ckpt_dir)
print("=" * 60)
