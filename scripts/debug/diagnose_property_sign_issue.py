"""Diagnose why generated structures show positive formation energies when targeting negative values."""
import sys
from pathlib import Path
import torch
import numpy as np
import json

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from models.diffusion.e3_network import E3DenoisingNetwork
from models.diffusion.diffusion_model import DiffusionProcess, NoiseSchedule

def diagnose_property_sign():
    """Diagnose the property sign issue."""
    print("=" * 70)
    print("PROPERTY SIGN ISSUE DIAGNOSIS")
    print("=" * 70)
    
    # Load checkpoint
    checkpoint_path = Path("results/diffusion_v2/best_checkpoint.pt")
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
    scaler_path = Path("data/processed/scaler_info.json")
    with open(scaler_path, "r") as f:
        scaler_info = json.load(f)
    
    # Test normalization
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
    
    # Test targets
    test_targets = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
    
    print("\n" + "=" * 70)
    print("NORMALIZATION TEST")
    print("=" * 70)
    print(f"{'Target (eV/atom)':>18} {'Normalized':>15} {'Expected Sign':>15}")
    print("-" * 50)
    
    for target in test_targets:
        normalized = normalize_property('formation_energy', target)
        expected_sign = 'negative' if target < 0 else 'positive'
        print(f"{target:>18.2f} {normalized:>15.4f} {expected_sign:>15}")
    
    # Test property embedding response
    print("\n" + "=" * 70)
    print("PROPERTY EMBEDDING RESPONSE TEST")
    print("=" * 70)
    
    # Test with negative and positive normalized values
    test_normalized = [-2.0, -1.0, 0.0, 1.0, 2.0]
    
    print(f"\n{'Normalized Input':>18} {'Embed Mean':>15} {'Embed Range':>20}")
    print("-" * 55)
    
    with torch.no_grad():
        for norm_val in test_normalized:
            prop_cond = torch.tensor([[norm_val]], dtype=torch.float32)
            
            if hasattr(model, 'property_projection'):
                prop_emb = model.property_projection(prop_cond)
            else:
                if hasattr(model, 'property_embed'):
                    prop_emb = model.property_embed(prop_cond)
                else:
                    continue
            
            emb_mean = prop_emb.mean().item()
            emb_min = prop_emb.min().item()
            emb_max = prop_emb.max().item()
            emb_range = f"[{emb_min:.2f}, {emb_max:.2f}]"
            
            print(f"{norm_val:>18.2f} {emb_mean:>15.4f} {emb_range:>20}")
    
    # Check if there's a sign flip in the embedding
    print("\n" + "=" * 70)
    print("SIGN ANALYSIS")
    print("=" * 70)
    
    with torch.no_grad():
        neg_emb = model.property_projection(torch.tensor([[-2.0]], dtype=torch.float32))
        pos_emb = model.property_projection(torch.tensor([[2.0]], dtype=torch.float32))
        
        neg_mean = neg_emb.mean().item()
        pos_mean = pos_emb.mean().item()
        
        print(f"\nNegative input (-2.0) embedding mean: {neg_mean:.4f}")
        print(f"Positive input (+2.0) embedding mean: {pos_mean:.4f}")
        print(f"Difference: {pos_mean - neg_mean:.4f}")
        
        if pos_mean > neg_mean:
            print("  [OK] Positive input produces higher embedding (expected)")
        else:
            print("  [WARNING] Positive input produces lower embedding (unexpected!)")
    
    # Check recent generation results
    print("\n" + "=" * 70)
    print("GENERATION RESULTS ANALYSIS")
    print("=" * 70)
    
    test_dirs = [
        "results/test_optimized",
        "results/test_optimized_2",
        "results/test_optimized_v2"
    ]
    
    for test_dir in test_dirs:
        metadata_path = Path(test_dir) / "candidates_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                data = json.load(f)
            
            if data:
                target = data[0]['target_value']
                normalized_target = normalize_property('formation_energy', target)
                predictions = [c['predictions']['formation_energy'] for c in data]
                avg_pred = np.mean(predictions)
                
                print(f"\n{test_dir}:")
                print(f"  Target: {target:.4f} eV/atom")
                print(f"  Normalized target: {normalized_target:.4f}")
                print(f"  Average prediction: {avg_pred:.4f} eV/atom")
                print(f"  Error: {abs(avg_pred - target):.4f} eV/atom")
                print(f"  Sign match: {'Yes' if (target < 0) == (avg_pred < 0) else 'No (ISSUE!)'}")
    
    print("\n" + "=" * 70)
    print("DIAGNOSIS COMPLETE")
    print("=" * 70)
    
    return True

if __name__ == "__main__":
    diagnose_property_sign()
