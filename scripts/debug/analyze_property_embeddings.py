"""Analyze property embeddings to check their range and distribution."""
import sys
from pathlib import Path
import torch
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from models.diffusion.e3_network import E3DenoisingNetwork

def analyze_property_embeddings():
    """Analyze property embeddings."""
    print("=" * 70)
    print("PROPERTY EMBEDDING ANALYSIS")
    print("=" * 70)
    
    # Load checkpoint to get model config
    checkpoint_path = Path("results/diffusion_v2/best_checkpoint.pt")
    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found at {checkpoint_path}")
        return False
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    config = checkpoint.get('config', {})
    
    # Check if config is nested
    if 'model' in config:
        model_config = config['model']
    else:
        model_config = config
    
    print("\nModel Config:")
    print(f"  Property embed dim: {model_config.get('property_embed_dim', config.get('property_embed_dim', 'Not set'))}")
    print(f"  Property dim: {model_config.get('property_dim', config.get('property_dim', 1))}")
    print(f"  Num elements: {model_config.get('num_elements', config.get('num_elements', 118))}")
    print(f"  Use lattice: {model_config.get('use_lattice', config.get('use_lattice', False))}")
    
    # Create model with correct parameters
    num_elements = model_config.get('num_elements', config.get('num_elements', 118))
    dim = model_config.get('dim', config.get('dim', 256))
    num_layers = model_config.get('num_layers', config.get('num_layers', 6))
    max_atoms = model_config.get('max_atoms', config.get('max_atoms', 20))
    property_dim = model_config.get('property_dim', config.get('property_dim', 1))
    use_lattice = model_config.get('use_lattice', config.get('use_lattice', False))
    property_embed_dim = model_config.get('property_embed_dim', config.get('property_embed_dim', 256))
    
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
    
    # Test property embeddings with various normalized values
    print("\n" + "=" * 70)
    print("PROPERTY EMBEDDING RANGE TEST")
    print("=" * 70)
    
    test_normalized_values = [-4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    
    print(f"\n{'Normalized Input':>18} {'Embed Mean':>12} {'Embed Std':>12} {'Embed Min':>12} {'Embed Max':>12}")
    print("-" * 70)
    
    with torch.no_grad():
        for norm_val in test_normalized_values:
            prop_cond = torch.tensor([[norm_val]], dtype=torch.float32)
            
            # Get property embedding
            if hasattr(model, 'property_projection'):
                prop_emb = model.property_projection(prop_cond)
            else:
                # Fallback: check if property_embed exists
                if hasattr(model, 'property_embed'):
                    prop_emb = model.property_embed(prop_cond)
                else:
                    print("ERROR: Cannot find property embedding layer")
                    return False
            
            emb_mean = prop_emb.mean().item()
            emb_std = prop_emb.std().item()
            emb_min = prop_emb.min().item()
            emb_max = prop_emb.max().item()
            
            print(f"{norm_val:>18.2f} {emb_mean:>12.4f} {emb_std:>12.4f} {emb_min:>12.4f} {emb_max:>12.4f}")
    
    # Check if embeddings are in reasonable range
    print("\n" + "=" * 70)
    print("EMBEDDING STATISTICS")
    print("=" * 70)
    
    all_embeddings = []
    with torch.no_grad():
        for norm_val in np.linspace(-4.0, 4.0, 100):
            prop_cond = torch.tensor([[norm_val]], dtype=torch.float32)
            if hasattr(model, 'property_projection'):
                prop_emb = model.property_projection(prop_cond)
            else:
                if hasattr(model, 'property_embed'):
                    prop_emb = model.property_embed(prop_cond)
                else:
                    continue
            all_embeddings.append(prop_emb.numpy())
    
    if all_embeddings:
        all_emb = np.concatenate(all_embeddings, axis=0)
        print(f"\nOverall Embedding Statistics:")
        print(f"  Mean: {all_emb.mean():.6f}")
        print(f"  Std: {all_emb.std():.6f}")
        print(f"  Min: {all_emb.min():.6f}")
        print(f"  Max: {all_emb.max():.6f}")
        print(f"  Has NaN: {np.isnan(all_emb).any()}")
        print(f"  Has Inf: {np.isinf(all_emb).any()}")
    
    # Test forward pass with different property conditions
    print("\n" + "=" * 70)
    print("FORWARD PASS WITH DIFFERENT PROPERTY CONDITIONS")
    print("=" * 70)
    
    batch_size = 2
    num_atoms = 10
    
    # Create dummy inputs - need to match model's expected format
    # atomic_types should be one-hot encoded: (batch, num_atoms, num_elements)
    atomic_types = torch.zeros(batch_size, num_atoms, num_elements)
    # Set random one-hot encoding
    for i in range(batch_size):
        for j in range(num_atoms):
            atomic_types[i, j, torch.randint(0, num_elements, (1,)).item()] = 1.0
    
    coordinates = torch.randn(batch_size, num_atoms, 3)
    mask = torch.ones(batch_size, num_atoms, dtype=torch.bool)
    t = torch.randint(0, 1000, (batch_size,))
    
    test_prop_conditions = [-2.0, -1.0, 0.0, 1.0, 2.0]
    
    print(f"\n{'Property Condition':>20} {'Output Mean':>15} {'Output Std':>15}")
    print("-" * 50)
    
    with torch.no_grad():
        for prop_val in test_prop_conditions:
            prop_cond = torch.tensor([[prop_val]], dtype=torch.float32).expand(batch_size, -1)
            
            output = model(coordinates, t, atomic_types, mask, prop_cond)
            
            out_mean = output.mean().item()
            out_std = output.std().item()
            
            print(f"{prop_val:>20.2f} {out_mean:>15.6f} {out_std:>15.6f}")
    
    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    
    return True

if __name__ == "__main__":
    analyze_property_embeddings()
