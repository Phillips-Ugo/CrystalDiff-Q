"""
Training script for transformer property predictor.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm

from models.predictor.transformer_predictor import TransformerPredictor, PropertyLoss
from device_utils import get_device_from_args


class CrystalDataset(Dataset):
    """Dataset for crystal structure data."""
    
    def __init__(self, features_path: Path):
        """
        Initialize dataset.
        
        Args:
            features_path: Path to features file (.pt or .h5).
        """
        self.features_path = features_path
        
        # Load features
        if features_path.suffix == ".pt":
            self.data = torch.load(features_path)
        elif features_path.suffix == ".h5":
            import h5py
            with h5py.File(features_path, "r") as f:
                self.data = {k: torch.from_numpy(f[k][:]) for k in f.keys()}
        else:
            raise ValueError(f"Unsupported file format: {features_path.suffix}")
        
        # Get dataset size
        self.size = len(self.data["atomic_types"])
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        """Get a single sample."""
        sample = {
            "atomic_types": self.data["atomic_types"][idx],
            "coordinates": self.data["coordinates"][idx],
            "mask": self.data["mask"][idx],
        }
        
        # Add lattice parameters if available
        if "lattice_parameters" in self.data:
            sample["lattice_parameters"] = self.data["lattice_parameters"][idx]
        
        # Add targets
        targets = {}
        if "formation_energy" in self.data:
            targets["formation_energy"] = self.data["formation_energy"][idx]
        if "formation_energy_normalized" in self.data:
            targets["formation_energy_normalized"] = self.data["formation_energy_normalized"][idx]
        if "band_gap" in self.data:
            targets["band_gap"] = self.data["band_gap"][idx]
        if "band_gap_normalized" in self.data:
            targets["band_gap_normalized"] = self.data["band_gap_normalized"][idx]
        
        sample["targets"] = targets
        return sample


def collate_fn(batch):
    """Collate function for DataLoader."""
    # Stack tensors
    collated = {
        "atomic_types": torch.stack([b["atomic_types"] for b in batch]),
        "coordinates": torch.stack([b["coordinates"] for b in batch]),
        "mask": torch.stack([b["mask"] for b in batch]),
    }
    
    # Stack lattice parameters if available
    if "lattice_parameters" in batch[0]:
        collated["lattice_parameters"] = torch.stack([b["lattice_parameters"] for b in batch])
    
    # Stack targets
    targets = {}
    for key in batch[0]["targets"].keys():
        targets[key] = torch.stack([b["targets"][key] for b in batch])
    collated["targets"] = targets
    
    return collated


def compute_metrics(predictions: Dict[str, torch.Tensor],
                   targets: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Compute evaluation metrics."""
    metrics = {}
    
    for prop_name in predictions.keys():
        if prop_name not in targets:
            continue
        
        pred = predictions[prop_name].cpu().numpy()
        targ = targets[prop_name].cpu().numpy()
        
        # Flatten arrays to 1D
        pred = pred.flatten()
        targ = targ.flatten()
        
        # Remove invalid values
        valid_mask = ~(np.isnan(pred) | np.isnan(targ))
        pred = pred[valid_mask]
        targ = targ[valid_mask]
        
        if len(pred) == 0:
            continue
        
        # MAE
        mae = np.mean(np.abs(pred - targ))
        metrics[f"{prop_name}_mae"] = float(mae)
        
        # RMSE
        rmse = np.sqrt(np.mean((pred - targ) ** 2))
        metrics[f"{prop_name}_rmse"] = float(rmse)
        
        # R²
        ss_res = np.sum((targ - pred) ** 2)
        ss_tot = np.sum((targ - np.mean(targ)) ** 2)
        r2 = 1 - (ss_res / (ss_tot + 1e-8))
        metrics[f"{prop_name}_r2"] = float(r2)
    
    return metrics


def train_epoch(model, dataloader, criterion, optimizer, device, use_normalized=True):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    all_predictions = {}
    all_targets = {}
    
    for batch in tqdm(dataloader, desc="Training"):
        # Move to device
        atomic_types = batch["atomic_types"].to(device)
        coordinates = batch["coordinates"].to(device)
        mask = batch["mask"].to(device)
        lattice_params = batch.get("lattice_parameters")
        if lattice_params is not None:
            lattice_params = lattice_params.to(device)
        
        # Get targets
        targets = {}
        for key, value in batch["targets"].items():
            if use_normalized and "normalized" in key:
                # Use normalized targets
                prop_name = key.replace("_normalized", "")
                targets[prop_name] = value.to(device)
            elif not use_normalized and "normalized" not in key:
                # Use unnormalized targets
                targets[key] = value.to(device)
        
        # Forward pass
        predictions = model(atomic_types, coordinates, mask, lattice_params)
        
        # Compute loss
        loss = criterion(predictions, targets)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        
        # Collect predictions and targets for metrics
        for key in predictions.keys():
            if key not in all_predictions:
                all_predictions[key] = []
                all_targets[key] = []
            all_predictions[key].append(predictions[key].detach())
            all_targets[key].append(targets[key])
    
    # Compute average loss and metrics
    avg_loss = total_loss / len(dataloader)
    
    # Concatenate predictions and targets
    for key in all_predictions.keys():
        all_predictions[key] = torch.cat(all_predictions[key])
        all_targets[key] = torch.cat(all_targets[key])
    
    metrics = compute_metrics(all_predictions, all_targets)
    metrics["loss"] = avg_loss
    
    return metrics


def validate(model, dataloader, criterion, device, use_normalized=True):
    """Validate model."""
    model.eval()
    total_loss = 0.0
    all_predictions = {}
    all_targets = {}
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            # Move to device
            atomic_types = batch["atomic_types"].to(device)
            coordinates = batch["coordinates"].to(device)
            mask = batch["mask"].to(device)
            lattice_params = batch.get("lattice_parameters")
            if lattice_params is not None:
                lattice_params = lattice_params.to(device)
            
            # Get targets
            targets = {}
            for key, value in batch["targets"].items():
                if use_normalized and "normalized" in key:
                    prop_name = key.replace("_normalized", "")
                    targets[prop_name] = value.to(device)
                elif not use_normalized and "normalized" not in key:
                    targets[key] = value.to(device)
            
            # Forward pass
            predictions = model(atomic_types, coordinates, mask, lattice_params)
            
            # Compute loss
            loss = criterion(predictions, targets)
            total_loss += loss.item()
            
            # Collect predictions and targets
            for key in predictions.keys():
                if key not in all_predictions:
                    all_predictions[key] = []
                    all_targets[key] = []
                all_predictions[key].append(predictions[key])
                all_targets[key].append(targets[key])
    
    # Compute average loss and metrics
    avg_loss = total_loss / len(dataloader)
    
    # Concatenate predictions and targets
    for key in all_predictions.keys():
        all_predictions[key] = torch.cat(all_predictions[key])
        all_targets[key] = torch.cat(all_targets[key])
    
    metrics = compute_metrics(all_predictions, all_targets)
    metrics["loss"] = avg_loss
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train transformer property predictor")
    parser.add_argument("--config", type=str, default="configs/predictor_config.yaml",
                       help="Path to config file")
    parser.add_argument("--data-dir", type=str, default="data/processed",
                       help="Directory containing feature files")
    parser.add_argument("--output-dir", type=str, default="results/predictor",
                       help="Output directory for checkpoints and logs")
    parser.add_argument("--device", type=str, default=None,
                       help="Device: cuda | dml | cpu. Auto: cuda > dml (Qualcomm/AMD/Intel) > cpu. Use dml for Adreno/Snapdragon GPU.")
    parser.add_argument("--batch-size", type=int, default=None,
                       help="Override config batch size (e.g. 8 or 16 for GPU stability on DirectML)")
    
    args = parser.parse_args()
    
    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        import yaml
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
        
        # Convert string scientific notation to float
        if isinstance(config["training"]["learning_rate"], str):
            config["training"]["learning_rate"] = float(config["training"]["learning_rate"])
        if isinstance(config["training"]["weight_decay"], str):
            config["training"]["weight_decay"] = float(config["training"]["weight_decay"])
    else:
        # Default config
        config = {
            "model": {
                "d_model": 256,
                "nhead": 8,
                "num_layers": 4,
                "dim_feedforward": 1024,
                "dropout": 0.1,
                "max_atoms": 20,
                "predict_formation_energy": True,
                "predict_bandgap": True,
                "use_lattice": True
            },
            "training": {
                "batch_size": 32,
                "num_epochs": 100,
                "learning_rate": 1e-4,
                "weight_decay": 1e-5,
                "loss_type": "mae",
                "use_normalized": True,
                "sign_loss_weight": 0.5,
                "early_stopping_patience": 10
            }
        }
    
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
        print(f"Using batch size: {config['training']['batch_size']}")
    
    # Device: cuda > dml (Adreno/AMD/Intel on Windows) > cpu. Use --device dml for Qualcomm GPU.
    device = get_device_from_args(args.device)
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Datasets
    data_dir = Path(args.data_dir)
    train_dataset = CrystalDataset(data_dir / "train_features.pt")
    val_dataset = CrystalDataset(data_dir / "val_features.pt")
    
    train_loader = DataLoader(
        train_dataset, batch_size=config["training"]["batch_size"],
        shuffle=True, collate_fn=collate_fn, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["training"]["batch_size"],
        shuffle=False, collate_fn=collate_fn, num_workers=0
    )
    
    # Model
    model = TransformerPredictor(**config["model"]).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = PropertyLoss(
        loss_type=config["training"]["loss_type"],
        sign_loss_weight=config["training"].get("sign_loss_weight", 0.0)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"]
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    
    # Training loop
    best_val_loss = float("inf")
    patience_counter = 0
    use_normalized = config["training"].get("use_normalized", True)
    
    for epoch in range(config["training"]["num_epochs"]):
        print(f"\nEpoch {epoch + 1}/{config['training']['num_epochs']}")
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, use_normalized
        )
        print(f"Train Loss: {train_metrics['loss']:.6f}")
        for key, value in train_metrics.items():
            if key != "loss":
                print(f"  {key}: {value:.6f}")
        
        # Validate
        val_metrics = validate(model, val_loader, criterion, device, use_normalized)
        print(f"Val Loss: {val_metrics['loss']:.6f}")
        for key, value in val_metrics.items():
            if key != "loss":
                print(f"  {key}: {value:.6f}")
        
        # Learning rate scheduling
        scheduler.step(val_metrics["loss"])
        
        # Save checkpoint
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "config": config
        }
        
        # Save latest
        torch.save(checkpoint, output_dir / "latest_checkpoint.pt")
        
        # Save best
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(checkpoint, output_dir / "best_checkpoint.pt")
            patience_counter = 0
            print("New best model saved!")
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= config["training"]["early_stopping_patience"]:
            print(f"Early stopping after {epoch + 1} epochs")
            break
    
    print("\nTraining complete!")
    print(f"Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()
