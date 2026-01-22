"""
Evaluate discovery performance metrics.
"""

import json
import time
from pathlib import Path
from typing import Dict, List
import numpy as np


def evaluate_discovery_performance(candidates_metadata_path: Path,
                                   training_metadata_path: Path,
                                   novelty_results_path: Path,
                                   output_path: Path) -> Dict:
    """
    Evaluate overall discovery performance.
    
    Args:
        candidates_metadata_path: Path to candidates metadata.
        training_metadata_path: Path to training metadata.
        novelty_results_path: Path to novelty analysis results.
        output_path: Path to save evaluation results.
        
    Returns:
        Dictionary with performance metrics.
    """
    # Load data
    with open(candidates_metadata_path, "r") as f:
        candidates = json.load(f)
    
    with open(novelty_results_path, "r") as f:
        novelty_results = json.load(f)
    
    # Compute metrics
    total_generated = len(candidates)
    novelty_stats = novelty_results.get("statistics", {})
    
    # Property prediction accuracy (if target is specified)
    target_property = candidates[0].get("target_property") if candidates else None
    target_value = candidates[0].get("target_value") if candidates else None
    
    if target_property and target_value:
        errors = [c.get("error", float("inf")) for c in candidates]
        avg_error = np.mean(errors)
        median_error = np.median(errors)
        success_rate = sum(1 for e in errors if e < 0.2) / len(errors) if errors else 0.0
    else:
        avg_error = None
        median_error = None
        success_rate = None
    
    # Novelty metrics
    novelty_rate = novelty_stats.get("novelty_rate", 0.0)
    composition_novelty_rate = novelty_stats.get("composition_novelty_rate", 0.0)
    
    # Performance summary
    metrics = {
        "total_candidates_generated": total_generated,
        "novelty_rate": novelty_rate,
        "composition_novelty_rate": composition_novelty_rate,
        "novel_structures_count": novelty_stats.get("novel_structures", 0),
        "property_prediction": {
            "target_property": target_property,
            "target_value": target_value,
            "average_error": avg_error,
            "median_error": median_error,
            "success_rate": success_rate
        },
        "discovery_acceleration": {
            "description": "Time to property prediction vs traditional methods",
            "note": "Traditional DFT: hours per structure, ML prediction: milliseconds"
        }
    }
    
    # Save results
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    print("Discovery Performance Metrics:")
    print(f"  Total candidates generated: {total_generated}")
    print(f"  Novelty rate: {novelty_rate:.2%}")
    print(f"  Composition novelty rate: {composition_novelty_rate:.2%}")
    if avg_error is not None:
        print(f"  Average property error: {avg_error:.4f}")
        print(f"  Success rate: {success_rate:.2%}")
    
    return metrics


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate discovery performance")
    parser.add_argument("--candidates-metadata", type=str, required=True,
                       help="Path to candidates metadata JSON")
    parser.add_argument("--training-metadata", type=str, required=True,
                       help="Path to training metadata JSON")
    parser.add_argument("--novelty-results", type=str, required=True,
                       help="Path to novelty analysis results JSON")
    parser.add_argument("--output", type=str, default="results/discovery_evaluation.json",
                       help="Output path")
    
    args = parser.parse_args()
    
    evaluate_discovery_performance(
        Path(args.candidates_metadata),
        Path(args.training_metadata),
        Path(args.novelty_results),
        Path(args.output)
    )
