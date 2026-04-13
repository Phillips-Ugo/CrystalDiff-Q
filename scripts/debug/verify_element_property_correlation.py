"""
Verify element-property correlation in training data.

Analyzes training data to verify element-property relationships
and identify if certain elements correlate with specific property values.
"""

import sys
from pathlib import Path
import torch
import numpy as np
from collections import defaultdict, Counter
import json

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.preprocessing.feature_extraction import FeatureExtractor


def analyze_element_property_correlation():
    """Analyze correlation between elements and formation energy."""
    data_path = Path("data/processed/train_features.pt")
    if not data_path.exists():
        print(f"ERROR: Training data not found at {data_path}")
        return
    
    print("=" * 70)
    print("ELEMENT-PROPERTY CORRELATION ANALYSIS")
    print("=" * 70)
    
    print(f"\nLoading training data from {data_path}...")
    data = torch.load(data_path, map_location="cpu")
    formation_energies = data["formation_energy"].numpy().flatten()
    atomic_types = data["atomic_types"].numpy()
    masks = data["mask"].numpy()
    
    feature_extractor = FeatureExtractor(max_atoms=20)
    
    # Collect element-property pairs
    element_properties = defaultdict(list)
    element_counts = Counter()
    
    for i in range(len(formation_energies)):
        fe = formation_energies[i]
        atom_indices = atomic_types[i].argmax(axis=-1)
        valid_mask = masks[i] > 0
        
        for atom_idx in atom_indices[valid_mask]:
            element_properties[atom_idx].append(fe)
            element_counts[atom_idx] += 1
    
    # Analyze each element
    print(f"\nAnalyzing {len(element_properties)} unique elements...")
    print("-" * 70)
    
    element_stats = {}
    for elem_idx in sorted(element_properties.keys()):
        props = element_properties[elem_idx]
        element_symbol = feature_extractor.elements[elem_idx].symbol
        
        mean_fe = np.mean(props)
        std_fe = np.std(props)
        median_fe = np.median(props)
        min_fe = np.min(props)
        max_fe = np.max(props)
        
        # Count positive vs negative
        positive_count = sum(1 for p in props if p > 0)
        negative_count = sum(1 for p in props if p < 0)
        
        element_stats[elem_idx] = {
            "symbol": element_symbol,
            "count": len(props),
            "mean_fe": mean_fe,
            "std_fe": std_fe,
            "median_fe": median_fe,
            "min_fe": min_fe,
            "max_fe": max_fe,
            "positive_ratio": positive_count / len(props) if props else 0,
            "negative_ratio": negative_count / len(props) if props else 0
        }
    
    # Sort by mean formation energy
    sorted_elements = sorted(element_stats.items(), key=lambda x: x[1]["mean_fe"])
    
    print("\nElements sorted by mean formation energy:")
    print("-" * 70)
    print(f"{'Element':<10} {'Count':<8} {'Mean FE':<10} {'Std FE':<10} {'Pos %':<8} {'Neg %':<8}")
    print("-" * 70)
    
    for elem_idx, stats in sorted_elements[:20]:  # Top 20 most stable
        print(f"{stats['symbol']:<10} {stats['count']:<8} {stats['mean_fe']:>9.3f} "
              f"{stats['std_fe']:>9.3f} {stats['positive_ratio']*100:>7.1f}% "
              f"{stats['negative_ratio']*100:>7.1f}%")
    
    print("\n...")
    print("\nMost unstable elements (highest mean FE):")
    print("-" * 70)
    for elem_idx, stats in sorted_elements[-10:]:  # Top 10 most unstable
        print(f"{stats['symbol']:<10} {stats['count']:<8} {stats['mean_fe']:>9.3f} "
              f"{stats['std_fe']:>9.3f} {stats['positive_ratio']*100:>7.1f}% "
              f"{stats['negative_ratio']*100:>7.1f}%")
    
    # Identify problematic elements (always positive)
    print("\n" + "=" * 70)
    print("PROBLEMATIC ELEMENTS (High positive ratio)")
    print("=" * 70)
    problematic = [(idx, stats) for idx, stats in element_stats.items() 
                   if stats["positive_ratio"] > 0.8 and stats["count"] > 10]
    
    if problematic:
        print(f"\nFound {len(problematic)} elements with >80% positive formation energies:")
        for elem_idx, stats in sorted(problematic, key=lambda x: x[1]["positive_ratio"], reverse=True):
            print(f"  {stats['symbol']}: {stats['positive_ratio']*100:.1f}% positive "
                  f"(mean: {stats['mean_fe']:.3f}, count: {stats['count']})")
    else:
        print("\nNo elements found with consistently positive formation energies")
    
    # Save results
    output_file = Path("debug_logs/element_property_correlation.json")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert to JSON-serializable format (convert numpy int64 keys to strings)
    json_stats = {}
    for elem_idx, stats in element_stats.items():
        json_stats[str(int(elem_idx))] = {  # Convert to string for JSON
            "symbol": stats["symbol"],
            "count": stats["count"],
            "mean_fe": float(stats["mean_fe"]),
            "std_fe": float(stats["std_fe"]),
            "median_fe": float(stats["median_fe"]),
            "min_fe": float(stats["min_fe"]),
            "max_fe": float(stats["max_fe"]),
            "positive_ratio": float(stats["positive_ratio"]),
            "negative_ratio": float(stats["negative_ratio"])
        }
    
    with open(output_file, "w") as f:
        json.dump(json_stats, f, indent=2)
    
    print(f"\nResults saved to {output_file}")
    
    return element_stats


if __name__ == "__main__":
    analyze_element_property_correlation()
