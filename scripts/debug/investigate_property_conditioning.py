"""Comprehensive investigation of property conditioning mechanism."""
import sys
from pathlib import Path
import torch
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from models.diffusion.e3_network import E3DenoisingNetwork
from models.diffusion.diffusion_model import DiffusionProcess, NoiseSchedule

def investigate_property_conditioning():
    """Investigate property conditioning mechanism."""
    print("=" * 70)
    print("PROPERTY CONDITIONING INVESTIGATION")
    print("=" * 70)
    
    # Load checkpoint
    checkpoint_path = Path("results/diffusion_v3_fixed/best_checkpoint.pt")
    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found at {checkpoint_path}")
        return False
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    config = checkpoint.get('config', {})
    
    if 'model' in config:
        model_config = config['model']
    else:
        model_config = config
    
    # Create model
    num_elements = model_config.get('num_elements', 118)
    dim = model_config.get('dim', 256)
    num_layers = model_config.get('num_layers', 6)
    max_atoms = model_config.get('max_atoms', 20)
    property_dim = model_config.get('property_dim', 1)
    use_lattice = model_config.get('use_lattice', False)
    property_embed_dim = model_config.get('property_embed_dim', 256)
    
    model = E3DenoisingNetwork(
        num_elements=num_elements,
        dim=dim,
        num_layers=num_layers,
        max_atoms=max_atoms,
        property_dim=property_dim,
        use_lattice=use_lattice,
        property_embed_dim=property_embed_dim
    )
    
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.eval()
    
    # Load scaler info
    import json
    scaler_path = Path("data/processed/scaler_info.json")
    with open(scaler_path, "r") as f:
        scaler_info = json.load(f)
    
    def normalize_property(property_name: str, value: float) -> float:
        if property_name not in scaler_info:
            return value
        scaler = scaler_info[property_name]
        if scaler["type"] == "standardization":
            normalized = (value - scaler["mean"]) / scaler["std"]
        elif scaler["type"] == "min_max":
            normalized = (value - scaler["min"]) / (scaler["max"] - scaler["min"] + 1e-8)
        else:
            return value
        if np.isnan(normalized) or np.isinf(normalized):
            return 0.0
        return float(normalized)
    
    print("\n" + "=" * 70)
    print("1. PROPERTY NORMALIZATION TEST")
    print("=" * 70)
    
    test_targets = [-2.0, -1.5, -1.0, 0.0, 1.0, 2.0]
    print(f"\n{'Target':>12} {'Normalized':>15} {'Sign Preserved':>15}")
    print("-" * 45)
    for target in test_targets:
        norm = normalize_property('formation_energy', target)
        sign_preserved = (target < 0) == (norm < 0)
        status = "[OK]" if sign_preserved else "[X]"
        print(f"{target:>12.2f} {norm:>15.4f} {status:>15}")
    
    print("\n" + "=" * 70)
    print("2. PROPERTY EMBEDDING ANALYSIS")
    print("=" * 70)
    
    # Test property embeddings
    test_normalized = [-2.0, -1.0, 0.0, 1.0, 2.0]
    
    print(f"\n{'Normalized Input':>18} {'Embed Mean':>15} {'Embed Std':>15} {'Sign Preserved':>15}")
    print("-" * 65)
    
    with torch.no_grad():
        for norm_val in test_normalized:
            prop_cond = torch.tensor([[norm_val]], dtype=torch.float32)
            prop_emb = model.property_projection(prop_cond)
            
            emb_mean = prop_emb.mean().item()
            emb_std = prop_emb.std().item()
            
            # Check if sign is preserved (negative input should give lower embedding)
            sign_preserved = "Unknown"
            if norm_val < 0:
                # Compare with positive input
                pos_emb = model.property_projection(torch.tensor([[2.0]], dtype=torch.float32))
                pos_mean = pos_emb.mean().item()
                sign_preserved = "[OK]" if emb_mean < pos_mean else "[X]"
            elif norm_val > 0:
                # Compare with negative input
                neg_emb = model.property_projection(torch.tensor([[-2.0]], dtype=torch.float32))
                neg_mean = neg_emb.mean().item()
                sign_preserved = "[OK]" if emb_mean > neg_mean else "[X]"
            
            print(f"{norm_val:>18.2f} {emb_mean:>15.4f} {emb_std:>15.4f} {sign_preserved:>15}")
    
    print("\n" + "=" * 70)
    print("3. FORWARD PASS WITH PROPERTY CONDITION")
    print("=" * 70)
    
    # Create test inputs
    batch_size = 2
    num_atoms = 10
    
    atomic_types = torch.zeros(batch_size, num_atoms, num_elements)
    for i in range(batch_size):
        for j in range(num_atoms):
            atomic_types[i, j, torch.randint(0, num_elements, (1,)).item()] = 1.0
    
    coordinates = torch.randn(batch_size, num_atoms, 3)
    mask = torch.ones(batch_size, num_atoms, dtype=torch.bool)
    t = torch.randint(0, 1000, (batch_size,))
    
    test_prop_conditions = [-2.0, -1.0, 0.0, 1.0, 2.0]
    
    print(f"\n{'Property Condition':>20} {'Output Mean':>15} {'Output Std':>15} {'Diff from Zero':>15}")
    print("-" * 65)
    
    outputs = []
    with torch.no_grad():
        for prop_val in test_prop_conditions:
            prop_cond = torch.tensor([[prop_val]], dtype=torch.float32).expand(batch_size, -1)
            
            output = model(coordinates, t, atomic_types, mask, prop_cond)
            
            out_mean = output.mean().item()
            out_std = output.std().item()
            diff_from_zero = abs(out_mean - 0.0)
            
            outputs.append((prop_val, out_mean, out_std))
            print(f"{prop_val:>20.2f} {out_mean:>15.6f} {out_std:>15.6f} {diff_from_zero:>15.6f}")
    
    # Check if outputs differ based on property condition
    print("\n" + "=" * 70)
    print("4. PROPERTY CONDITION IMPACT ANALYSIS")
    print("=" * 70)
    
    neg_output = outputs[0][1]  # -2.0
    pos_output = outputs[-1][1]  # +2.0
    zero_output = outputs[2][1]  # 0.0
    
    print(f"\nOutput differences:")
    print(f"  Negative (-2.0) vs Zero (0.0): {abs(neg_output - zero_output):.6f}")
    print(f"  Positive (+2.0) vs Zero (0.0): {abs(pos_output - zero_output):.6f}")
    print(f"  Negative (-2.0) vs Positive (+2.0): {abs(neg_output - pos_output):.6f}")
    
    if abs(neg_output - pos_output) < 0.01:
        print("\n  [WARNING] Property condition has minimal impact on output!")
        print("  The property signal may be too weak.")
    else:
        print("\n  [OK] Property condition affects output")
    
    print("\n" + "=" * 70)
    print("5. PROPERTY EMBEDDING WEIGHT ANALYSIS")
    print("=" * 70)
    
    # Check property projection weights
    if hasattr(model, 'property_projection'):
        for i, layer in enumerate(model.property_projection):
            if isinstance(layer, torch.nn.Linear):
                weight_mean = layer.weight.data.mean().item()
                weight_std = layer.weight.data.std().item()
                weight_abs_mean = layer.weight.data.abs().mean().item()
                print(f"\nLayer {i} (Linear):")
                print(f"  Weight mean: {weight_mean:.6f}")
                print(f"  Weight std: {weight_std:.6f}")
                print(f"  Weight abs mean: {weight_abs_mean:.6f}")
    
    print("\n" + "=" * 70)
    print("6. MULTI-LAYER PROPERTY INJECTION CHECK")
    print("=" * 70)
    
    # Check if property is injected at multiple layers
    print("\nChecking property injection in forward pass...")
    print("(This requires modifying the model to log property injection)")
    
    print("\n" + "=" * 70)
    print("INVESTIGATION COMPLETE")
    print("=" * 70)
    
    return True

if __name__ == "__main__":
    investigate_property_conditioning()
