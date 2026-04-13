"""
Diagnostic script to analyze element distributions.

Analyzes element distributions loaded from training data
and verifies they match target property ranges.
"""

import sys
from pathlib import Path
import torch
import numpy as np
from collections import Counter
import json

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.preprocessing.feature_extraction import FeatureExtractor


def load_element_distributions():
    """Load element distributions from training data."""
    data_path = Path("data/processed/train_features.pt")
    if not data_path.exists():
        print(f"ERROR: Training data not found at {data_path}")
        return {}
    
    print(f"Loading training data from {data_path}...")
    data = torch.load(data_path, map_location="cpu")
    formation_energies = data["formation_energy"].numpy().flatten()
    atomic_types = data["atomic_types"].numpy()
    masks = data["mask"].numpy()
    
    print(f"Loaded {len(formation_energies)} structures")
    print(f"Formation energy range: [{formation_energies.min():.2f}, {formation_energies.max():.2f}]")
    print(f"Mean: {formation_energies.mean():.2f}, Std: {formation_energies.std():.2f}")
    
    # Define property ranges
    ranges = {
        "very_stable": (-5.0, -2.0),
        "stable": (-2.0, -0.5),
        "moderate": (-0.5, 0.5),
        "unstable": (0.5, 2.0),
        "very_unstable": (2.0, 5.0)
    }
    
    distributions = {}
    feature_extractor = FeatureExtractor(max_atoms=20)
    
    for name, (min_fe, max_fe) in ranges.items():
        mask = (formation_energies >= min_fe) & (formation_energies < max_fe)
        count = mask.sum()
        
        print(f"\n{name} ({min_fe} to {max_fe}): {count} structures")
        
        if count == 0:
            print(f"  WARNING: No structures in range {name}")
            continue
        
        elements = []
        for i in np.where(mask)[0]:
            atom_indices = atomic_types[i].argmax(axis=-1)
            valid_mask = masks[i] > 0
            elements.extend(atom_indices[valid_mask].tolist())
        
        if not elements:
            print(f"  WARNING: No elements extracted for {name}")
            continue
        
        element_counts = Counter(elements)
        total = sum(element_counts.values())
        
        # Convert to probabilities
        probs = {elem: count / total for elem, count in element_counts.items()}
        
        # Get top 10 elements
        top_elements = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:10]
        
        print(f"  Total atoms: {total}")
        print(f"  Unique elements: {len(element_counts)}")
        print(f"  Top 10 elements:")
        for elem_idx, prob in top_elements:
            element_symbol = feature_extractor.elements[elem_idx].symbol
            print(f"    {element_symbol} (Z={elem_idx+1}): {prob:.4f}")
        
        distributions[name] = {
            "elements": list(probs.keys()),
            "probabilities": list(probs.values()),
            "count": count,
            "total_atoms": total
        }
    
    return distributions


def verify_distribution_for_target(target_value: float, distributions: dict):
    """Verify which distribution would be used for a target value."""
    if target_value < -2.0:
        dist_name = "very_stable"
    elif target_value < -0.5:
        dist_name = "stable"
    elif target_value < 0.5:
        dist_name = "moderate"
    elif target_value < 2.0:
        dist_name = "unstable"
    else:
        dist_name = "very_unstable"
    
    print(f"\nTarget value: {target_value} eV/atom")
    print(f"Would use distribution: {dist_name}")
    
    if dist_name in distributions:
        dist = distributions[dist_name]
        print(f"  Available: Yes")
        print(f"  Structures in range: {dist['count']}")
        print(f"  Total atoms: {dist['total_atoms']}")
        print(f"  Unique elements: {len(dist['elements'])}")
    else:
        print(f"  Available: No (would use fallback)")
    
    return dist_name


def main():
    """Main diagnostic function."""
    print("=" * 70)
    print("ELEMENT SAMPLING DIAGNOSTIC")
    print("=" * 70)
    
    distributions = load_element_distributions()
    
    if not distributions:
        print("\nERROR: No distributions loaded. Check training data.")
        return
    
    print("\n" + "=" * 70)
    print("DISTRIBUTION SUMMARY")
    print("=" * 70)
    for name, dist in distributions.items():
        print(f"{name}: {dist['count']} structures, {dist['total_atoms']} atoms, "
              f"{len(dist['elements'])} unique elements")
    
    print("\n" + "=" * 70)
    print("TEST TARGET VALUES")
    print("=" * 70)
    test_targets = [-2.0, -1.5, -1.0, 0.0, 0.5, 1.0]
    for target in test_targets:
        verify_distribution_for_target(target, distributions)
    
    # Save distributions to JSON for inspection
    output_file = Path("debug_logs/element_distributions.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to JSON-serializable format
    json_distributions = {}
    for name, dist in distributions.items():
        json_distributions[name] = {
            "elements": [int(e) for e in dist["elements"]],  # Convert numpy int64 to Python int
            "probabilities": [float(p) for p in dist["probabilities"]],  # Convert numpy float to Python float
            "count": int(dist["count"]),
            "total_atoms": int(dist["total_atoms"])
        }
    
    with open(output_file, "w") as f:
        json.dump(json_distributions, f, indent=2)
    
    print(f"\nDistributions saved to {output_file}")


if __name__ == "__main__":
    main()
