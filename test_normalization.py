"""Test property normalization."""
import json
import numpy as np

scaler = json.load(open('data/processed/scaler_info.json'))

def normalize(prop, value):
    if prop not in scaler:
        return value
    s = scaler[prop]
    if s["type"] == "standardization":
        return (value - s["mean"]) / s["std"]
    elif s["type"] == "min_max":
        return (value - s["min"]) / (s["max"] - s["min"] + 1e-8)
    return value

# Test targets
targets = [-2.0, 0.5, -1.0, 1.0]
print("Property Normalization Test:")
print("=" * 50)
for target in targets:
    norm = normalize("formation_energy", target)
    print(f"Target: {target:6.2f} eV/atom -> Normalized: {norm:6.3f}")
print("=" * 50)
print(f"\nTraining data mean: {scaler['formation_energy']['mean']:.3f}")
print(f"Training data std:  {scaler['formation_energy']['std']:.3f}")
