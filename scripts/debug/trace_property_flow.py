"""Trace property condition flow through the entire generation process."""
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

def trace_property_flow():
    """Trace property condition through generation."""
    print("=" * 70)
    print("PROPERTY FLOW TRACE")
    print("=" * 70)
    
    # Load checkpoint
    checkpoint_path = Path("results/diffusion_v3_fixed/best_checkpoint.pt")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    config = checkpoint.get('config', {})
    
    if 'model' in config:
        model_config = config['model']
    else:
        model_config = config
    
    # Create model
    model = E3DenoisingNetwork(**model_config)
    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    model.eval()
    
    # Load scaler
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
    
    # Test targets
    test_targets = [-2.0, -1.5, -1.0]
    
    print("\n" + "=" * 70)
    print("NORMALIZATION ANALYSIS")
    print("=" * 70)
    
    print(f"\n{'Target':>12} {'Normalized':>15} {'Sign Lost?':>12} {'Issue':>30}")
    print("-" * 70)
    
    for target in test_targets:
        norm = normalize_property('formation_energy', target)
        sign_lost = (target < 0) != (norm < 0)
        issue = "Sign lost in normalization!" if sign_lost else "OK"
        print(f"{target:>12.2f} {norm:>15.4f} {'Yes' if sign_lost else 'No':>12} {issue:>30}")
    
    print("\n" + "=" * 70)
    print("PROPERTY EMBEDDING MAGNITUDE ANALYSIS")
    print("=" * 70)
    
    # Check embedding magnitudes
    test_normalized = [-2.0, -1.0, 0.0, 1.0, 2.0]
    
    print(f"\n{'Normalized Input':>18} {'Embed Mean':>15} {'Embed Max':>15} {'Embed Min':>15}")
    print("-" * 65)
    
    with torch.no_grad():
        for norm_val in test_normalized:
            prop_cond = torch.tensor([[norm_val]], dtype=torch.float32)
            prop_emb = model.property_projection(prop_cond)
            
            emb_mean = prop_emb.mean().item()
            emb_max = prop_emb.max().item()
            emb_min = prop_emb.min().item()
            
            print(f"{norm_val:>18.2f} {emb_mean:>15.4f} {emb_max:>15.4f} {emb_min:>15.4f}")
    
    print("\n" + "=" * 70)
    print("PROPERTY INJECTION WEIGHT ANALYSIS")
    print("=" * 70)
    
    # Check the actual weights used in injection
    print("\nFrom code analysis:")
    print("  Initial injection: 3.0x property embedding")
    print("  Re-injection (every other layer): 0.8x property embedding")
    print("  Total layers: 6")
    print("  Re-injections: 3 (at layers 1, 3, 5)")
    
    # Calculate effective property signal strength
    initial_weight = 3.0
    reinjection_weight = 0.8
    num_reinjections = 3
    
    print(f"\nEffective property signal:")
    print(f"  Initial: {initial_weight}x")
    print(f"  Re-injections: {num_reinjections} x {reinjection_weight}x = {num_reinjections * reinjection_weight}x")
    print(f"  Total: {initial_weight + num_reinjections * reinjection_weight}x")
    
    print("\n" + "=" * 70)
    print("CLASSIFIER-FREE GUIDANCE ANALYSIS")
    print("=" * 70)
    
    # Simulate classifier-free guidance
    guidance_scale = 15.0  # From generate_candidates.py
    
    print(f"\nGuidance scale: {guidance_scale}")
    print(f"Formula: noise = noise_uncond + guidance_scale * (noise_cond - noise_uncond)")
    
    # Test with different property conditions
    batch_size = 1
    num_atoms = 10
    num_elements = model_config.get('num_elements', 118)
    
    atomic_types = torch.zeros(batch_size, num_atoms, num_elements)
    for j in range(num_atoms):
        atomic_types[0, j, torch.randint(0, num_elements, (1,)).item()] = 1.0
    
    coordinates = torch.randn(batch_size, num_atoms, 3)
    mask = torch.ones(batch_size, num_atoms, dtype=torch.bool)
    t = torch.randint(500, 1000, (batch_size,))  # Later timestep
    
    test_props = [-2.0, -1.0, 0.0, 1.0, 2.0]
    
    print(f"\n{'Property':>12} {'Cond Noise':>15} {'Uncond Noise':>15} {'Guided Noise':>15}")
    print("-" * 60)
    
    with torch.no_grad():
        for prop_val in test_props:
            prop_cond = torch.tensor([[prop_val]], dtype=torch.float32)
            
            # Conditional
            noise_cond = model(coordinates, t, atomic_types, mask, prop_cond)
            noise_cond_mean = noise_cond.mean().item()
            
            # Unconditional
            noise_uncond = model(coordinates, t, atomic_types, mask, None)
            noise_uncond_mean = noise_uncond.mean().item()
            
            # Guided
            noise_guided = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
            noise_guided_mean = noise_guided.mean().item()
            
            print(f"{prop_val:>12.2f} {noise_cond_mean:>15.6f} {noise_uncond_mean:>15.6f} {noise_guided_mean:>15.6f}")
    
    print("\n" + "=" * 70)
    print("KEY FINDINGS")
    print("=" * 70)
    
    print("\n1. Normalization Issue:")
    print("   - Target -1.0 normalizes to 0.2266 (positive!)")
    print("   - This causes sign loss for targets near the mean")
    print("   - Mean: -1.298, Std: 1.317")
    print("   - Targets between -1.298 and 0 normalize to positive values")
    
    print("\n2. Property Signal Strength:")
    print("   - Property condition DOES affect output")
    print("   - But the effect is relatively small (~0.11 difference)")
    print("   - May need stronger conditioning")
    
    print("\n3. Recommendations:")
    print("   - Fix normalization to preserve sign better")
    print("   - Increase property injection weights")
    print("   - Consider different normalization strategy")
    print("   - Increase guidance scale further")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    trace_property_flow()
