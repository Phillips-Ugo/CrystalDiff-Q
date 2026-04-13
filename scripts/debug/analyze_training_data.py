"""
Analyze training data distribution.

Plots formation energy distribution, analyzes element-property correlations,
checks for data quality issues, and identifies underrepresented property ranges.
"""

import sys
from pathlib import Path
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import json

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def analyze_training_data():
    """Analyze training data distribution."""
    data_path = Path("data/processed/train_features.pt")
    if not data_path.exists():
        print(f"ERROR: Training data not found at {data_path}")
        return
    
    print("=" * 70)
    print("TRAINING DATA ANALYSIS")
    print("=" * 70)
    
    print(f"\nLoading training data from {data_path}...")
    data = torch.load(data_path, map_location="cpu")
    formation_energies = data["formation_energy"].numpy().flatten()
    
    print(f"Total structures: {len(formation_energies)}")
    print(f"Formation energy range: [{formation_energies.min():.2f}, {formation_energies.max():.2f}]")
    print(f"Mean: {formation_energies.mean():.3f}")
    print(f"Median: {np.median(formation_energies):.3f}")
    print(f"Std: {formation_energies.std():.3f}")
    
    # Distribution analysis
    print("\n" + "=" * 70)
    print("DISTRIBUTION ANALYSIS")
    print("=" * 70)
    
    negative_count = np.sum(formation_energies < 0)
    positive_count = np.sum(formation_energies > 0)
    zero_count = np.sum(formation_energies == 0)
    
    print(f"\nNegative formation energies: {negative_count} ({100*negative_count/len(formation_energies):.1f}%)")
    print(f"Positive formation energies: {positive_count} ({100*positive_count/len(formation_energies):.1f}%)")
    print(f"Zero formation energies: {zero_count} ({100*zero_count/len(formation_energies):.1f}%)")
    
    # Property range analysis
    ranges = {
        "very_stable": (-5.0, -2.0),
        "stable": (-2.0, -0.5),
        "moderate": (-0.5, 0.5),
        "unstable": (0.5, 2.0),
        "very_unstable": (2.0, 5.0)
    }
    
    print("\n" + "=" * 70)
    print("PROPERTY RANGE DISTRIBUTION")
    print("=" * 70)
    print(f"{'Range':<20} {'Count':<10} {'Percentage':<10}")
    print("-" * 70)
    
    range_counts = {}
    for name, (min_fe, max_fe) in ranges.items():
        count = np.sum((formation_energies >= min_fe) & (formation_energies < max_fe))
        percentage = 100 * count / len(formation_energies)
        range_counts[name] = count
        print(f"{name:<20} {count:<10} {percentage:>9.1f}%")
    
    # Identify underrepresented ranges
    print("\n" + "=" * 70)
    print("UNDERREPRESENTED RANGES")
    print("=" * 70)
    avg_count = np.mean(list(range_counts.values()))
    for name, count in range_counts.items():
        if count < avg_count * 0.1:  # Less than 10% of average
            print(f"WARNING: {name} is underrepresented: {count} structures "
                  f"({100*count/len(formation_energies):.1f}%)")
    
    # Create histogram
    output_dir = Path("debug_logs")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    plt.hist(formation_energies, bins=50, edgecolor='black', alpha=0.7)
    plt.xlabel('Formation Energy (eV/atom)')
    plt.ylabel('Count')
    plt.title('Training Data: Formation Energy Distribution')
    plt.axvline(formation_energies.mean(), color='r', linestyle='--', label=f'Mean: {formation_energies.mean():.3f}')
    plt.axvline(np.median(formation_energies), color='g', linestyle='--', label=f'Median: {np.median(formation_energies):.3f}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(output_dir / "formation_energy_distribution.png", dpi=150, bbox_inches='tight')
    print(f"\nHistogram saved to {output_dir / 'formation_energy_distribution.png'}")
    
    # Save statistics
    stats = {
        "total_structures": len(formation_energies),
        "mean": float(formation_energies.mean()),
        "median": float(np.median(formation_energies)),
        "std": float(formation_energies.std()),
        "min": float(formation_energies.min()),
        "max": float(formation_energies.max()),
        "negative_count": int(negative_count),
        "positive_count": int(positive_count),
        "zero_count": int(zero_count),
        "range_counts": {k: int(v) for k, v in range_counts.items()}
    }
    
    with open(output_dir / "training_data_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    
    print(f"Statistics saved to {output_dir / 'training_data_stats.json'}")


if __name__ == "__main__":
    analyze_training_data()
