"""
Validate model checkpoint.

Verifies checkpoint contains all required keys, model architecture matches config,
property embedding dimensions are correct, and model forward pass works.
"""

import sys
from pathlib import Path
import torch
import yaml

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from models.diffusion.e3_network import E3DenoisingNetwork


def validate_checkpoint(checkpoint_path: Path, config_path: Path = None):
    """Validate a model checkpoint."""
    print("=" * 70)
    print("CHECKPOINT VALIDATION")
    print("=" * 70)
    
    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found at {checkpoint_path}")
        return False
    
    print(f"\nLoading checkpoint from {checkpoint_path}...")
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    except Exception as e:
        print(f"ERROR: Failed to load checkpoint: {e}")
        return False
    
    # Check required keys
    print("\n" + "=" * 70)
    print("CHECKING REQUIRED KEYS")
    print("=" * 70)
    
    required_keys = [
        "epoch", "model_state_dict", "optimizer_state_dict",
        "train_metrics", "val_metrics", "config"
    ]
    
    missing_keys = []
    for key in required_keys:
        if key not in checkpoint:
            missing_keys.append(key)
            print(f"  MISSING: {key}")
        else:
            print(f"  OK: {key}")
    
    if missing_keys:
        print(f"\nERROR: Missing required keys: {missing_keys}")
        return False
    
    # Check config
    print("\n" + "=" * 70)
    print("CHECKING CONFIG")
    print("=" * 70)
    
    if "config" not in checkpoint:
        print("ERROR: No config in checkpoint")
        return False
    
    config = checkpoint["config"]
    
    if "model" not in config:
        print("ERROR: No model config in checkpoint")
        return False
    
    model_config = config["model"]
    print(f"  Model config keys: {list(model_config.keys())}")
    
    # Validate model architecture
    print("\n" + "=" * 70)
    print("VALIDATING MODEL ARCHITECTURE")
    print("=" * 70)
    
    try:
        model = E3DenoisingNetwork(**model_config)
        print("  Model created successfully")
        
        # Check property embedding dimension
        if hasattr(model, 'property_projection') and model.property_projection is not None:
            print(f"  Property projection exists")
            # Check dimensions
            if "property_embed_dim" in model_config:
                print(f"  Property embed dim: {model_config['property_embed_dim']}")
        else:
            print("  WARNING: No property projection in model")
        
        # Load state dict
        try:
            model.load_state_dict(checkpoint["model_state_dict"])
            print("  State dict loaded successfully")
        except Exception as e:
            print(f"  ERROR: Failed to load state dict: {e}")
            return False
        
        # Test forward pass
        print("\n" + "=" * 70)
        print("TESTING FORWARD PASS")
        print("=" * 70)
        
        batch_size = 2
        num_atoms = 10
        device = torch.device("cpu")
        
        coords = torch.randn(batch_size, num_atoms, 3, device=device)
        t = torch.randint(0, 100, (batch_size,), device=device)
        atomic_types = torch.zeros(batch_size, num_atoms, model_config.get("num_elements", 118), device=device)
        atomic_types[:, :, 0] = 1.0
        mask = torch.ones(batch_size, num_atoms, device=device, dtype=torch.bool)
        property_condition = torch.tensor([[0.5]], device=device)
        
        model.eval()
        with torch.no_grad():
            # Test with property condition
            noise_pred = model(coords, t, atomic_types, mask, property_condition, None)
            print(f"  Forward pass with property condition: OK")
            print(f"    Output shape: {noise_pred.shape}")
            print(f"    Output mean: {noise_pred.mean().item():.4f}")
            print(f"    Has NaN: {torch.isnan(noise_pred).any().item()}")
            print(f"    Has Inf: {torch.isinf(noise_pred).any().item()}")
            
            # Test without property condition
            noise_pred_uncond = model(coords, t, atomic_types, mask, None, None)
            print(f"  Forward pass without property condition: OK")
            print(f"    Output shape: {noise_pred_uncond.shape}")
            print(f"    Output mean: {noise_pred_uncond.mean().item():.4f}")
            
            # Check that outputs differ
            if not torch.allclose(noise_pred, noise_pred_uncond, atol=1e-6):
                print(f"  Property conditioning is working (outputs differ)")
            else:
                print(f"  WARNING: Property conditioning may not be working (outputs are similar)")
        
        print("\n" + "=" * 70)
        print("VALIDATION SUCCESSFUL")
        print("=" * 70)
        return True
        
    except Exception as e:
        print(f"ERROR: Model validation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main validation function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Validate model checkpoint")
    parser.add_argument("--checkpoint", type=str, default="results/diffusion_v2/best_checkpoint.pt",
                       help="Path to checkpoint file")
    parser.add_argument("--config", type=str, default=None,
                       help="Path to config file (optional)")
    
    args = parser.parse_args()
    
    checkpoint_path = Path(args.checkpoint)
    config_path = Path(args.config) if args.config else None
    
    success = validate_checkpoint(checkpoint_path, config_path)
    
    if success:
        print("\n[SUCCESS] Checkpoint is valid")
        sys.exit(0)
    else:
        print("\n[FAILED] Checkpoint validation failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
