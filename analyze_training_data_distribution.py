"""Analyze training data distribution for formation energies."""
import sys
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

import torch

print("=" * 70)
print("TRAINING DATA DISTRIBUTION ANALYSIS")
print("=" * 70)

# Load training data
data_path = Path("data/processed/train_features.pt")
if not data_path.exists():
    print(f"ERROR: Training data not found at {data_path}")
    sys.exit(1)

print(f"\nLoading training data from {data_path}...")
data = torch.load(data_path, map_location='cpu')

# Extract formation energies
if "formation_energy" in data:
    fe_raw = data["formation_energy"].numpy().flatten()
    print(f"Found {len(fe_raw)} structures with formation_energy")
else:
    print("ERROR: formation_energy not found in data")
    fe_raw = None

if "formation_energy_normalized" in data:
    fe_norm = data["formation_energy_normalized"].numpy().flatten()
    print(f"Found {len(fe_norm)} structures with formation_energy_normalized")
else:
    print("WARNING: formation_energy_normalized not found in data")
    fe_norm = None

# Load scaler info
scaler_path = Path("data/processed/scaler_info.json")
scaler_info = None
if scaler_path.exists():
    with open(scaler_path, "r") as f:
        scaler_info = json.load(f)
    print(f"Loaded scaler info from {scaler_path}")

print("\n" + "=" * 70)
print("RAW FORMATION ENERGY STATISTICS")
print("=" * 70)

if fe_raw is not None:
    print(f"Total samples: {len(fe_raw)}")
    print(f"Mean: {np.mean(fe_raw):.4f} eV/atom")
    print(f"Std: {np.std(fe_raw):.4f} eV/atom")
    print(f"Min: {np.min(fe_raw):.4f} eV/atom")
    print(f"Max: {np.max(fe_raw):.4f} eV/atom")
    print(f"Median: {np.median(fe_raw):.4f} eV/atom")
    
    # Sign distribution
    negative_count = np.sum(fe_raw < 0)
    positive_count = np.sum(fe_raw > 0)
    zero_count = np.sum(fe_raw == 0)
    
    print(f"\nSign Distribution:")
    print(f"  Negative (< 0): {negative_count} ({negative_count/len(fe_raw)*100:.2f}%)")
    print(f"  Zero (= 0): {zero_count} ({zero_count/len(fe_raw)*100:.2f}%)")
    print(f"  Positive (> 0): {positive_count} ({positive_count/len(fe_raw)*100:.2f}%)")
    
    # Range distribution
    very_stable = np.sum(fe_raw < -2.0)
    stable = np.sum((fe_raw >= -2.0) & (fe_raw < -1.0))
    moderate = np.sum((fe_raw >= -1.0) & (fe_raw < 0))
    unstable = np.sum((fe_raw >= 0) & (fe_raw < 1.0))
    very_unstable = np.sum(fe_raw >= 1.0)
    
    print(f"\nRange Distribution:")
    print(f"  Very Stable (< -2.0): {very_stable} ({very_stable/len(fe_raw)*100:.2f}%)")
    print(f"  Stable (-2.0 to -1.0): {stable} ({stable/len(fe_raw)*100:.2f}%)")
    print(f"  Moderate (-1.0 to 0): {moderate} ({moderate/len(fe_raw)*100:.2f}%)")
    print(f"  Unstable (0 to 1.0): {unstable} ({unstable/len(fe_raw)*100:.2f}%)")
    print(f"  Very Unstable (> 1.0): {very_unstable} ({very_unstable/len(fe_raw)*100:.2f}%)")
    
    # Percentiles
    print(f"\nPercentiles:")
    for p in [5, 10, 25, 50, 75, 90, 95]:
        val = np.percentile(fe_raw, p)
        print(f"  {p}th: {val:.4f} eV/atom")

print("\n" + "=" * 70)
print("NORMALIZED FORMATION ENERGY STATISTICS")
print("=" * 70)

if fe_norm is not None:
    print(f"Total samples: {len(fe_norm)}")
    print(f"Mean: {np.mean(fe_norm):.4f}")
    print(f"Std: {np.std(fe_norm):.4f}")
    print(f"Min: {np.min(fe_norm):.4f}")
    print(f"Max: {np.max(fe_norm):.4f}")
    print(f"Median: {np.median(fe_norm):.4f}")
    
    # Sign distribution
    negative_count = np.sum(fe_norm < 0)
    positive_count = np.sum(fe_norm > 0)
    zero_count = np.sum(fe_norm == 0)
    
    print(f"\nSign Distribution (Normalized):")
    print(f"  Negative (< 0): {negative_count} ({negative_count/len(fe_norm)*100:.2f}%)")
    print(f"  Zero (= 0): {zero_count} ({zero_count/len(fe_norm)*100:.2f}%)")
    print(f"  Positive (> 0): {positive_count} ({positive_count/len(fe_norm)*100:.2f}%)")

# Scaler info
if scaler_info and "formation_energy" in scaler_info:
    print("\n" + "=" * 70)
    print("SCALER INFORMATION")
    print("=" * 70)
    scaler = scaler_info["formation_energy"]
    print(f"Type: {scaler.get('type', 'unknown')}")
    if "mean" in scaler:
        print(f"Mean: {scaler['mean']:.4f}")
    if "std" in scaler:
        print(f"Std: {scaler['std']:.4f}")
    if "min" in scaler:
        print(f"Min: {scaler['min']:.4f}")
    if "max" in scaler:
        print(f"Max: {scaler['max']:.4f}")

# Create visualizations
output_dir = Path("results/training_data_analysis")
output_dir.mkdir(parents=True, exist_ok=True)

if fe_raw is not None:
    # Histogram (heavier lines / fonts for print and LaTeX inclusion)
    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "axes.linewidth": 1.2,
            "lines.linewidth": 2.0,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Raw formation energy histogram
    axes[0, 0].hist(fe_raw, bins=50, edgecolor="black", linewidth=1.4, alpha=0.82)
    axes[0, 0].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero')
    axes[0, 0].axvline(np.mean(fe_raw), color='green', linestyle='--', linewidth=2, label=f'Mean: {np.mean(fe_raw):.3f}')
    axes[0, 0].set_xlabel('Formation Energy (eV/atom)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Raw Formation Energy Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Normalized formation energy histogram
    if fe_norm is not None:
        axes[0, 1].hist(fe_norm, bins=50, edgecolor="black", linewidth=1.4, alpha=0.82)
        axes[0, 1].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero')
        axes[0, 1].axvline(np.mean(fe_norm), color='green', linestyle='--', linewidth=2, label=f'Mean: {np.mean(fe_norm):.3f}')
        axes[0, 1].set_xlabel('Normalized Formation Energy')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].set_title('Normalized Formation Energy Distribution')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
    
    # Sign distribution pie chart
    negative_count = np.sum(fe_raw < 0)
    positive_count = np.sum(fe_raw > 0)
    zero_count = np.sum(fe_raw == 0)
    
    if negative_count > 0 or positive_count > 0:
        labels = []
        sizes = []
        colors = []
        
        if negative_count > 0:
            labels.append(f'Negative\n({negative_count})')
            sizes.append(negative_count)
            colors.append('blue')
        if zero_count > 0:
            labels.append(f'Zero\n({zero_count})')
            sizes.append(zero_count)
            colors.append('gray')
        if positive_count > 0:
            labels.append(f'Positive\n({positive_count})')
            sizes.append(positive_count)
            colors.append('red')
        
        axes[1, 0].pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"linewidth": 1.2, "edgecolor": "black"},
            textprops={"fontsize": 11},
        )
        axes[1, 0].set_title('Sign Distribution')
    
    # CDF plot
    sorted_fe = np.sort(fe_raw)
    y = np.arange(1, len(sorted_fe) + 1) / len(sorted_fe)
    axes[1, 1].plot(sorted_fe, y, linewidth=2.5, color="0.15")
    axes[1, 1].axvline(0, color='red', linestyle='--', linewidth=2, label='Zero')
    axes[1, 1].set_xlabel('Formation Energy (eV/atom)')
    axes[1, 1].set_ylabel('Cumulative Probability')
    axes[1, 1].set_title('Cumulative Distribution Function')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "formation_energy_distribution.png", dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved to {output_dir / 'formation_energy_distribution.png'}")
    plt.close()

# Save statistics
stats = {
    "raw_formation_energy": {
        "count": len(fe_raw) if fe_raw is not None else 0,
        "mean": float(np.mean(fe_raw)) if fe_raw is not None else None,
        "std": float(np.std(fe_raw)) if fe_raw is not None else None,
        "min": float(np.min(fe_raw)) if fe_raw is not None else None,
        "max": float(np.max(fe_raw)) if fe_raw is not None else None,
        "median": float(np.median(fe_raw)) if fe_raw is not None else None,
        "negative_count": int(np.sum(fe_raw < 0)) if fe_raw is not None else 0,
        "positive_count": int(np.sum(fe_raw > 0)) if fe_raw is not None else 0,
        "zero_count": int(np.sum(fe_raw == 0)) if fe_raw is not None else 0,
        "negative_percentage": float(np.sum(fe_raw < 0) / len(fe_raw) * 100) if fe_raw is not None else 0,
        "positive_percentage": float(np.sum(fe_raw > 0) / len(fe_raw) * 100) if fe_raw is not None else 0,
    },
    "normalized_formation_energy": {
        "count": len(fe_norm) if fe_norm is not None else 0,
        "mean": float(np.mean(fe_norm)) if fe_norm is not None else None,
        "std": float(np.std(fe_norm)) if fe_norm is not None else None,
        "min": float(np.min(fe_norm)) if fe_norm is not None else None,
        "max": float(np.max(fe_norm)) if fe_norm is not None else None,
        "median": float(np.median(fe_norm)) if fe_norm is not None else None,
        "negative_count": int(np.sum(fe_norm < 0)) if fe_norm is not None else None,
        "positive_count": int(np.sum(fe_norm > 0)) if fe_norm is not None else None,
    }
}

with open(output_dir / "distribution_stats.json", "w") as f:
    json.dump(stats, f, indent=2)

print(f"\nStatistics saved to {output_dir / 'distribution_stats.json'}")

# Key findings
print("\n" + "=" * 70)
print("KEY FINDINGS")
print("=" * 70)

if fe_raw is not None:
    negative_pct = np.sum(fe_raw < 0) / len(fe_raw) * 100
    positive_pct = np.sum(fe_raw > 0) / len(fe_raw) * 100
    
    if negative_pct < 10:
        print("[!] WARNING: Very few negative formation energies in training data")
        print(f"    Only {negative_pct:.1f}% of structures have negative formation energy")
        print("    This could explain why the model cannot generate negative values")
    elif negative_pct < 30:
        print("[!] CAUTION: Relatively few negative formation energies")
        print(f"    Only {negative_pct:.1f}% of structures have negative formation energy")
        print("    Consider data augmentation or weighted sampling")
    else:
        print(f"[OK] Reasonable distribution of negative formation energies ({negative_pct:.1f}%)")
    
    if np.mean(fe_raw) > 0.5:
        print(f"[!] WARNING: Mean formation energy is positive ({np.mean(fe_raw):.3f} eV/atom)")
        print("    This suggests a bias toward positive values in the dataset")
    elif np.mean(fe_raw) > 0:
        print(f"[!] CAUTION: Mean formation energy is slightly positive ({np.mean(fe_raw):.3f} eV/atom)")
    else:
        print(f"[OK] Mean formation energy is negative ({np.mean(fe_raw):.3f} eV/atom)")

print("\n" + "=" * 70)
