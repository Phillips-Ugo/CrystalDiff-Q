"""Test normalization fix."""
import sys
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).parent))

from scripts.generate_candidates import PropertyGuidedGenerator
import torch

# Load scaler
with open("data/processed/scaler_info.json", "r") as f:
    scaler_info = json.load(f)

# Create generator (need proper initialization)
device = torch.device('cpu')
gen = PropertyGuidedGenerator(None, None, None, device, scaler_info)

# Test values
test_vals = [-2.0, -1.5, -1.0, -0.5, 0.0]

print("Normalization Test:")
print(f"{'Target':>10} {'Normalized':>15} {'Sign Preserved':>15}")
print("-" * 42)

for v in test_vals:
    norm = gen.normalize_property('formation_energy', v)
    sign_ok = (v < 0) == (norm < 0)
    status = "[OK]" if sign_ok else "[X]"
    print(f"{v:>10.2f} {norm:>15.4f} {status:>15}")
