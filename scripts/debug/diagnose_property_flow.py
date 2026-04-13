"""
Diagnostic script to trace property condition through network.

Traces how property conditions propagate through the diffusion model
and verifies they're not being lost or corrupted.
"""

import sys
from pathlib import Path
import torch
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from models.diffusion.e3_network import E3DenoisingNetwork
from models.diffusion.diffusion_model import DiffusionProcess, NoiseSchedule


class PropertyFlowTracer:
    """Trace property condition flow through network."""
    
    def __init__(self, model: E3DenoisingNetwork):
        """Initialize tracer."""
        self.model = model
        self.traces = []
    
    def trace_forward(self,
                     coordinates: torch.Tensor,
                     timesteps: torch.Tensor,
                     atomic_types: torch.Tensor,
                     mask: torch.Tensor,
                     property_condition: torch.Tensor,
                     lattice_params: torch.Tensor = None):
        """Trace forward pass and log intermediate values."""
        batch_size, num_atoms, _ = coordinates.shape
        
        trace = {
            "input_property_condition": property_condition.cpu().numpy().tolist(),
            "property_condition_shape": list(property_condition.shape),
            "property_condition_stats": {
                "mean": property_condition.mean().item(),
                "std": property_condition.std().item(),
                "min": property_condition.min().item(),
                "max": property_condition.max().item(),
                "has_nan": torch.isnan(property_condition).any().item(),
                "has_inf": torch.isinf(property_condition).any().item()
            }
        }
        
        # Check property projection
        if self.model.property_projection is not None:
            with torch.no_grad():
                prop_emb = self.model.property_projection(property_condition)
                
                trace["property_embedding"] = {
                    "shape": list(prop_emb.shape),
                    "mean": prop_emb.mean().item(),
                    "std": prop_emb.std().item(),
                    "min": prop_emb.min().item(),
                    "max": prop_emb.max().item(),
                    "has_nan": torch.isnan(prop_emb).any().item(),
                    "has_inf": torch.isinf(prop_emb).any().item()
                }
                
                # Check expanded embedding
                prop_emb_expanded = prop_emb.unsqueeze(1).expand(-1, num_atoms, -1)
                trace["property_embedding_expanded"] = {
                    "shape": list(prop_emb_expanded.shape),
                    "mean": prop_emb_expanded.mean().item(),
                    "std": prop_emb_expanded.std().item()
                }
        
        # Run full forward pass
        with torch.no_grad():
            noise_pred = self.model(
                coordinates, timesteps, atomic_types, mask,
                property_condition, lattice_params
            )
            
            trace["output_noise"] = {
                "shape": list(noise_pred.shape),
                "mean": noise_pred.mean().item(),
                "std": noise_pred.std().item(),
                "min": noise_pred.min().item(),
                "max": noise_pred.max().item(),
                "has_nan": torch.isnan(noise_pred).any().item(),
                "has_inf": torch.isinf(noise_pred).any().item()
            }
        
        self.traces.append(trace)
        return trace


def test_property_condition_flow():
    """Test property condition flow through network."""
    print("=" * 70)
    print("PROPERTY CONDITION FLOW DIAGNOSTIC")
    print("=" * 70)
    
    device = torch.device("cpu")
    
    # Create model
    model = E3DenoisingNetwork(
        num_elements=118,
        dim=256,
        num_layers=6,
        max_atoms=20,
        property_dim=1,
        use_lattice=True,
        property_embed_dim=256
    ).to(device)
    model.eval()
    
    tracer = PropertyFlowTracer(model)
    
    batch_size = 2
    num_atoms = 10
    
    # Create test inputs
    coords = torch.randn(batch_size, num_atoms, 3, device=device)
    t = torch.randint(0, 100, (batch_size,), device=device)
    atomic_types = torch.zeros(batch_size, num_atoms, 118, device=device)
    atomic_types[:, :, 0] = 1.0  # All H
    mask = torch.ones(batch_size, num_atoms, device=device, dtype=torch.bool)
    
    # Test with different property conditions
    test_conditions = [
        ("Negative (stable)", torch.tensor([[-0.5]], device=device)),
        ("Neutral", torch.tensor([[0.0]], device=device)),
        ("Positive (unstable)", torch.tensor([[1.0]], device=device)),
        ("Very negative", torch.tensor([[-2.0]], device=device)),
        ("Very positive", torch.tensor([[2.0]], device=device))
    ]
    
    print("\nTesting property condition flow...")
    print("-" * 70)
    
    for name, prop_cond in test_conditions:
        print(f"\n{name}:")
        print(f"  Input property condition: {prop_cond.cpu().numpy().flatten()}")
        
        trace = tracer.trace_forward(coords, t, atomic_types, mask, prop_cond, None)
        
        print(f"  Property embedding mean: {trace['property_embedding']['mean']:.4f}")
        print(f"  Property embedding std: {trace['property_embedding']['std']:.4f}")
        print(f"  Output noise mean: {trace['output_noise']['mean']:.4f}")
        print(f"  Output noise std: {trace['output_noise']['std']:.4f}")
        print(f"  Has NaN: {trace['output_noise']['has_nan']}")
        print(f"  Has Inf: {trace['output_noise']['has_inf']}")
    
    # Test classifier-free guidance
    print("\n" + "=" * 70)
    print("TESTING CLASSIFIER-FREE GUIDANCE")
    print("=" * 70)
    
    noise_schedule = NoiseSchedule(schedule_type="cosine", num_steps=1000)
    diffusion = DiffusionProcess(noise_schedule)
    
    prop_cond = torch.tensor([[0.5]], device=device)
    guidance_scale = 2.0
    
    with torch.no_grad():
        # Conditional
        noise_cond = model(coords, t, atomic_types, mask, prop_cond, None)
        # Unconditional
        noise_uncond = model(coords, t, atomic_types, mask, None, None)
        # Guided
        noise_guided = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
    
    print(f"\nConditional noise mean: {noise_cond.mean().item():.4f}")
    print(f"Unconditional noise mean: {noise_uncond.mean().item():.4f}")
    print(f"Guided noise mean: {noise_guided.mean().item():.4f}")
    print(f"Difference (cond - uncond): {(noise_cond - noise_uncond).mean().item():.4f}")
    print(f"Guidance effect: {(noise_guided - noise_uncond).mean().item():.4f}")
    
    # Verify guidance formula
    expected_guidance = guidance_scale * (noise_cond - noise_uncond).mean().item()
    actual_guidance = (noise_guided - noise_uncond).mean().item()
    print(f"\nExpected guidance effect: {expected_guidance:.4f}")
    print(f"Actual guidance effect: {actual_guidance:.4f}")
    print(f"Match: {abs(expected_guidance - actual_guidance) < 1e-5}")


if __name__ == "__main__":
    test_property_condition_flow()
