"""Test property conditioning in the model."""
import torch
import numpy as np
from pathlib import Path
import sys

# Add project root
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from models.diffusion.e3_network import E3DenoisingNetwork
from models.diffusion.diffusion_model import DiffusionProcess, NoiseSchedule

# Load model
device = torch.device("cpu")
ckpt = torch.load("results/diffusion_v2/best_checkpoint.pt", map_location=device)
config = ckpt["config"]["model"]

model = E3DenoisingNetwork(**config).to(device)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()

# Test with different property conditions
batch_size = 2
num_atoms = 10
dim = config["dim"]

# Create dummy inputs
coords = torch.randn(batch_size, num_atoms, 3, device=device)
t = torch.randint(0, 100, (batch_size,), device=device)
atomic_types = torch.zeros(batch_size, num_atoms, config["num_elements"], device=device)
atomic_types[:, :, 0] = 1.0  # All H atoms
mask = torch.ones(batch_size, num_atoms, device=device, dtype=torch.bool)

# Test property conditions
test_conditions = [
    None,  # Unconditional
    torch.tensor([[-0.5]], device=device).expand(batch_size, -1),  # Negative (stable)
    torch.tensor([[0.0]], device=device).expand(batch_size, -1),   # Neutral
    torch.tensor([[1.0]], device=device).expand(batch_size, -1),   # Positive (unstable)
]

print("Testing property conditioning...")
print("=" * 70)

for i, prop_cond in enumerate(test_conditions):
    with torch.no_grad():
        noise_pred = model(coords, t, atomic_types, mask, prop_cond, None)
    
    prop_str = "None" if prop_cond is None else f"{prop_cond[0, 0].item():.2f}"
    noise_norm = noise_pred.norm().item()
    print(f"Property condition: {prop_str:>6} | Noise prediction norm: {noise_norm:.4f}")

print("=" * 70)
print("\nIf noise predictions are similar across conditions, property conditioning is weak.")
print("If they differ significantly, property conditioning is working.")
