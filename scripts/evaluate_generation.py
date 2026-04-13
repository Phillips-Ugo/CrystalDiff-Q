"""
Evaluate generation quality.

Computes property accuracy metrics (MAE, RMSE, R²), tracks success rate,
generates detailed reports with visualizations, and compares to training data.
"""

import sys
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import List, Dict, Any

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def compute_metrics(predictions: List[float], targets: List[float]) -> Dict[str, float]:
    """Compute accuracy metrics."""
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    errors = predictions - targets
    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    
    # R² score
    ss_res = np.sum((targets - predictions) ** 2)
    ss_tot = np.sum((targets - np.mean(targets)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    
    # Success rate (within threshold)
    threshold_05 = np.sum(np.abs(errors) < 0.5) / len(errors)
    threshold_10 = np.sum(np.abs(errors) < 1.0) / len(errors)
    threshold_20 = np.sum(np.abs(errors) < 2.0) / len(errors)
    
    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "success_rate_0.5": float(threshold_05),
        "success_rate_1.0": float(threshold_10),
        "success_rate_2.0": float(threshold_20),
        "mean_error": float(np.mean(errors)),
        "median_error": float(np.median(np.abs(errors))),
        "min_error": float(np.min(np.abs(errors))),
        "max_error": float(np.max(np.abs(errors)))
    }


def evaluate_generation_results(metadata_path: Path, output_dir: Path):
    """Evaluate generation results from metadata file."""
    print("=" * 70)
    print("GENERATION EVALUATION")
    print("=" * 70)
    
    if not metadata_path.exists():
        print(f"ERROR: Metadata file not found: {metadata_path}")
        return
    
    with open(metadata_path, "r") as f:
        candidates = json.load(f)
    
    if not candidates:
        print("ERROR: No candidates in metadata file")
        return
    
    print(f"\nEvaluating {len(candidates)} candidates...")
    
    # Extract predictions and targets
    target_property = candidates[0]["target_property"]
    target_value = candidates[0]["target_value"]
    
    predictions = [c["predictions"][target_property] for c in candidates]
    targets = [target_value] * len(candidates)
    errors = [abs(p - target_value) for p in predictions]
    
    # Compute metrics
    metrics = compute_metrics(predictions, targets)
    
    print("\n" + "=" * 70)
    print("METRICS")
    print("=" * 70)
    print(f"MAE: {metrics['mae']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"R²: {metrics['r2']:.4f}")
    print(f"\nSuccess Rates:")
    print(f"  Within 0.5: {metrics['success_rate_0.5']*100:.1f}%")
    print(f"  Within 1.0: {metrics['success_rate_1.0']*100:.1f}%")
    print(f"  Within 2.0: {metrics['success_rate_2.0']*100:.1f}%")
    print(f"\nError Statistics:")
    print(f"  Mean: {metrics['mean_error']:.4f}")
    print(f"  Median: {metrics['median_error']:.4f}")
    print(f"  Min: {metrics['min_error']:.4f}")
    print(f"  Max: {metrics['max_error']:.4f}")
    
    # Create visualization
    output_dir.mkdir(parents=True, exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Prediction vs target scatter
    axes[0].scatter(targets, predictions, alpha=0.6)
    axes[0].plot([min(targets), max(targets)], [min(targets), max(targets)], 'r--', label='Perfect')
    axes[0].set_xlabel('Target Value')
    axes[0].set_ylabel('Predicted Value')
    axes[0].set_title(f'{target_property}: Predictions vs Target')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Error distribution
    axes[1].hist(errors, bins=20, edgecolor='black', alpha=0.7)
    axes[1].axvline(metrics['mae'], color='r', linestyle='--', label=f'MAE: {metrics["mae"]:.3f}')
    axes[1].set_xlabel('Absolute Error')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Error Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "evaluation_plots.png", dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to {output_dir / 'evaluation_plots.png'}")
    
    # Save metrics
    report = {
        "target_property": target_property,
        "target_value": target_value,
        "num_candidates": len(candidates),
        "metrics": metrics,
        "predictions": predictions,
        "errors": errors
    }
    
    with open(output_dir / "evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)
    
    print(f"Report saved to {output_dir / 'evaluation_report.json'}")


def main():
    """Main evaluation function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate generation results")
    parser.add_argument("--metadata", type=str, required=True,
                       help="Path to candidates metadata JSON file")
    parser.add_argument("--output-dir", type=str, default="results/evaluation",
                       help="Output directory for reports")
    
    args = parser.parse_args()
    
    metadata_path = Path(args.metadata)
    output_dir = Path(args.output_dir)
    
    evaluate_generation_results(metadata_path, output_dir)


if __name__ == "__main__":
    main()
