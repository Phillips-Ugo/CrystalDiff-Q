"""Debug property conditions during generation."""
import torch
import json
import numpy as np
from pathlib import Path
import sys

project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# Load scaler info
with open("data/processed/scaler_info.json", "r") as f:
    scaler_info = json.load(f)

def normalize_property(property_name, value):
    """Normalize property value."""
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

# Test different targets
targets = [-2.0, -1.5, -1.0, 0.0, 0.5, 1.0]

print("Property Condition Normalization Check:")
print("=" * 70)
print(f"{'Target (eV/atom)':<20} {'Normalized':<15} {'Interpretation'}")
print("=" * 70)

for target in targets:
    norm = normalize_property("formation_energy", target)
    if norm < -1.0:
        interp = "Very stable"
    elif norm < 0.0:
        interp = "Stable"
    elif norm < 1.0:
        interp = "Moderate"
    else:
        interp = "Unstable"
    print(f"{target:>10.2f}          {norm:>10.4f}     {interp}")

print("=" * 70)
print(f"\nTraining data mean: {scaler_info['formation_energy']['mean']:.3f}")
print(f"Training data std:  {scaler_info['formation_energy']['std']:.3f}")
print(f"\nNormalized range: [-4.0, 4.0] is clamped during generation")
print(f"Actual training range: ~[-3.0, 4.0] (normalized)")
