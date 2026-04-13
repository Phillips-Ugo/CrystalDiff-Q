"""
Evaluation script for transformer property predictor.
"""

import argparse
import sys
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from models.predictor.transformer_predictor import TransformerPredictor
from scripts.train_predictor import CrystalDataset, collate_fn, compute_metrics


def evaluate_speed(model, dataloader, device, num_samples=100):
    """Evaluate prediction speed."""
    model.eval()
    
    times = []
    sample_count = 0
    
    with torch.no_grad():
        for batch in dataloader:
            if sample_count >= num_samples:
                break
            
            atomic_types = batch["atomic_types"].to(device)
            coordinates = batch["coordinates"].to(device)
            mask = batch["mask"].to(device)
            lattice_params = batch.get("lattice_parameters")
            if lattice_params is not None:
                lattice_params = lattice_params.to(device)
            
            # Time prediction
            start = time.time()
            _ = model(atomic_types, coordinates, mask, lattice_params)
            end = time.time()
            
            batch_size = atomic_types.size(0)
            times.extend([(end - start) / batch_size] * batch_size)
            sample_count += batch_size
    
    times = np.array(times[:num_samples])
    return {
        "mean_time_ms": np.mean(times) * 1000,
        "std_time_ms": np.std(times) * 1000,
        "min_time_ms": np.min(times) * 1000,
        "max_time_ms": np.max(times) * 1000
    }


def plot_predictions(predictions, targets, property_name, output_path):
    """Plot predicted vs actual values."""
    pred = predictions[property_name].cpu().numpy()
    targ = targets[property_name].cpu().numpy()
    
    # Flatten arrays to 1D
    pred = pred.flatten()
    targ = targ.flatten()
    
    # Remove invalid values
    valid_mask = ~(np.isnan(pred) | np.isnan(targ))
    pred = pred[valid_mask]
    targ = targ[valid_mask]
    
    plt.figure(figsize=(8, 8))
    plt.scatter(targ, pred, alpha=0.5)
    
    # Diagonal line
    min_val = min(pred.min(), targ.min())
    max_val = max(pred.max(), targ.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect prediction')
    
    plt.xlabel(f'Actual {property_name}')
    plt.ylabel(f'Predicted {property_name}')
    plt.title(f'{property_name} Prediction')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Evaluate transformer property predictor")
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--data-dir", type=str, default="data/processed",
                       help="Directory containing feature files")
    parser.add_argument("--split", type=str, default="test",
                       choices=["train", "val", "test"],
                       help="Data split to evaluate")
    parser.add_argument("--output-dir", type=str, default="results/predictor",
                       help="Output directory for results")
    parser.add_argument("--device", type=str, default=None,
                       help="Device to use")
    
    args = parser.parse_args()
    
    # Device
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load checkpoint
    checkpoint_path = Path(args.checkpoint)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]
    
    # Model
    model = TransformerPredictor(**config["model"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    # Dataset
    data_dir = Path(args.data_dir)
    dataset = CrystalDataset(data_dir / f"{args.split}_features.pt")
    dataloader = DataLoader(
        dataset, batch_size=32, shuffle=False,
        collate_fn=collate_fn, num_workers=0
    )
    
    # Evaluate
    print(f"\nEvaluating on {args.split} set...")
    model.eval()
    
    all_predictions = {}
    all_targets = {}
    
    with torch.no_grad():
        for batch in dataloader:
            atomic_types = batch["atomic_types"].to(device)
            coordinates = batch["coordinates"].to(device)
            mask = batch["mask"].to(device)
            lattice_params = batch.get("lattice_parameters")
            if lattice_params is not None:
                lattice_params = lattice_params.to(device)
            
            # Predictions
            predictions = model(atomic_types, coordinates, mask, lattice_params)
            
            # Targets (use normalized if available)
            targets = {}
            for key, value in batch["targets"].items():
                if "normalized" in key:
                    prop_name = key.replace("_normalized", "")
                    targets[prop_name] = value.to(device)
                elif "normalized" not in key:
                    targets[key] = value.to(device)
            
            # Collect
            for key in predictions.keys():
                if key not in all_predictions:
                    all_predictions[key] = []
                    all_targets[key] = []
                all_predictions[key].append(predictions[key])
                all_targets[key].append(targets[key])
    
    # Concatenate
    for key in all_predictions.keys():
        all_predictions[key] = torch.cat(all_predictions[key])
        all_targets[key] = torch.cat(all_targets[key])
    
    # Compute metrics
    metrics = compute_metrics(all_predictions, all_targets)
    
    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.6f}")
    
    # Evaluate speed
    print("\nEvaluating prediction speed...")
    speed_metrics = evaluate_speed(model, dataloader, device)
    print(f"Mean prediction time: {speed_metrics['mean_time_ms']:.2f} ms")
    print(f"Std prediction time: {speed_metrics['std_time_ms']:.2f} ms")
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save metrics
    import json
    results = {
        "metrics": metrics,
        "speed": speed_metrics
    }
    with open(output_dir / f"{args.split}_evaluation.json", "w") as f:
        json.dump(results, f, indent=2)
    
    # Plot predictions
    for prop_name in all_predictions.keys():
        plot_path = output_dir / f"{args.split}_{prop_name}_predictions.png"
        plot_predictions(all_predictions, all_targets, prop_name, plot_path)
        print(f"Saved plot to {plot_path}")
    
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
