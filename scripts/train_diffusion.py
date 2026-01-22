"""
Training script for E(3)-equivariant diffusion model.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm

from models.diffusion.diffusion_model import DiffusionProcess, NoiseSchedule
from models.diffusion.e3_network import E3DenoisingNetwork
from scripts.train_predictor import CrystalDataset, collate_fn


def train_epoch(model, diffusion, dataloader, optimizer, device, use_property_condition=True):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    
    for batch in tqdm(dataloader, desc="Training"):
        # Move to device
        atomic_types = batch["atomic_types"].to(device)
        coordinates = batch["coordinates"].to(device)
        mask = batch["mask"].to(device)
        lattice_params = batch.get("lattice_parameters")
        if lattice_params is not None:
            lattice_params = lattice_params.to(device)
        
        batch_size = atomic_types.size(0)
        
        # Sample timesteps
        t = diffusion.noise_schedule.sample_timesteps(batch_size, device)
        
        # Sample noise
        noise = torch.randn_like(coordinates)
        
        # Forward diffusion: add noise to coordinates
        noisy_coords = diffusion.q_sample(coordinates, t, noise)
        
        # Apply mask
        mask_expanded = mask.unsqueeze(-1)
        noisy_coords = noisy_coords * mask_expanded
        
        # Prepare property condition if available
        property_condition = None
        if use_property_condition:
            # Use formation energy if available
            if "formation_energy_normalized" in batch["targets"]:
                fe = batch["targets"]["formation_energy_normalized"].to(device)
                property_condition = fe.unsqueeze(-1)  # (batch, 1)
            elif "formation_energy" in batch["targets"]:
                fe = batch["targets"]["formation_energy"].to(device)
                property_condition = fe.unsqueeze(-1)
        
        # Predict noise
        predicted_noise = model(
            noisy_coords, t, atomic_types, mask,
            property_condition, lattice_params
        )
        
        # Compute loss (MSE between predicted and actual noise)
        loss = nn.MSELoss()(predicted_noise, noise)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    return {"loss": avg_loss}


def validate(model, diffusion, dataloader, device, use_property_condition=True):
    """Validate model."""
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            # Move to device
            atomic_types = batch["atomic_types"].to(device)
            coordinates = batch["coordinates"].to(device)
            mask = batch["mask"].to(device)
            lattice_params = batch.get("lattice_parameters")
            if lattice_params is not None:
                lattice_params = lattice_params.to(device)
            
            batch_size = atomic_types.size(0)
            
            # Sample timesteps
            t = diffusion.noise_schedule.sample_timesteps(batch_size, device)
            
            # Sample noise
            noise = torch.randn_like(coordinates)
            
            # Forward diffusion
            noisy_coords = diffusion.q_sample(coordinates, t, noise)
            
            # Apply mask
            mask_expanded = mask.unsqueeze(-1)
            noisy_coords = noisy_coords * mask_expanded
            
            # Prepare property condition
            property_condition = None
            if use_property_condition:
                if "formation_energy_normalized" in batch["targets"]:
                    fe = batch["targets"]["formation_energy_normalized"].to(device)
                    property_condition = fe.unsqueeze(-1)
                elif "formation_energy" in batch["targets"]:
                    fe = batch["targets"]["formation_energy"].to(device)
                    property_condition = fe.unsqueeze(-1)
            
            # Predict noise
            predicted_noise = model(
                noisy_coords, t, atomic_types, mask,
                property_condition, lattice_params
            )
            
            # Compute loss
            loss = nn.MSELoss()(predicted_noise, noise)
            total_loss += loss.item()
    
    avg_loss = total_loss / len(dataloader)
    return {"loss": avg_loss}


def main():
    parser = argparse.ArgumentParser(description="Train E(3)-equivariant diffusion model")
    parser.add_argument("--config", type=str, default="configs/diffusion_config.yaml",
                       help="Path to config file")
    parser.add_argument("--data-dir", type=str, default="data/processed",
                       help="Directory containing feature files")
    parser.add_argument("--output-dir", type=str, default="results/diffusion",
                       help="Output directory for checkpoints and logs")
    parser.add_argument("--device", type=str, default=None,
                       help="Device to use")
    
    args = parser.parse_args()
    
    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        import yaml
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    else:
        # Default config
        config = {
            "noise_schedule": {
                "schedule_type": "cosine",
                "num_steps": 1000
            },
            "model": {
                "num_elements": 118,
                "dim": 256,
                "num_layers": 6,
                "max_atoms": 20,
                "property_dim": 1,
                "use_lattice": True
            },
            "training": {
                "batch_size": 16,
                "num_epochs": 200,
                "learning_rate": 1e-4,
                "weight_decay": 1e-5,
                "use_property_condition": True,
                "early_stopping_patience": 20
            }
        }
    
    # Device
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Noise schedule
    noise_schedule = NoiseSchedule(**config["noise_schedule"])
    diffusion = DiffusionProcess(noise_schedule)
    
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
    model = E3DenoisingNetwork(**config["model"]).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"]
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True
    )
    
    # Training loop
    best_val_loss = float("inf")
    patience_counter = 0
    use_property_condition = config["training"].get("use_property_condition", True)
    
    for epoch in range(config["training"]["num_epochs"]):
        print(f"\nEpoch {epoch + 1}/{config['training']['num_epochs']}")
        
        # Train
        train_metrics = train_epoch(
            model, diffusion, train_loader, optimizer, device, use_property_condition
        )
        print(f"Train Loss: {train_metrics['loss']:.6f}")
        
        # Validate
        val_metrics = validate(
            model, diffusion, val_loader, device, use_property_condition
        )
        print(f"Val Loss: {val_metrics['loss']:.6f}")
        
        # Learning rate scheduling
        scheduler.step(val_metrics["loss"])
        
        # Save checkpoint
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "noise_schedule_state": {
                "betas": noise_schedule.betas,
                "alphas_cumprod": noise_schedule.alphas_cumprod
            },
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
