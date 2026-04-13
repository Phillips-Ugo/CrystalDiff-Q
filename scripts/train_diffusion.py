"""
Training script for E(3)-equivariant diffusion model.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm

from models.diffusion.diffusion_model import DiffusionProcess, NoiseSchedule
from models.diffusion.e3_network import E3DenoisingNetwork
from device_utils import get_device_from_args
from models.predictor.transformer_predictor import TransformerPredictor
from scripts.train_predictor import CrystalDataset, collate_fn


def train_epoch(model, diffusion, dataloader, optimizer, device, use_property_condition=True,
                predictor_model=None, property_loss_weight=0.1, property_loss_max_t=200,
                property_dropout_prob=0.25, use_sign_condition=False, sign_loss_weight=0.0,
                property_loss_cap=10.0, coordinate_augmentation=False):
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    total_noise_loss = 0.0
    total_property_loss = 0.0
    total_sign_loss = 0.0
    property_loss_count = 0
    
    for batch in tqdm(dataloader, desc="Training"):
        # Move to device
        atomic_types = batch["atomic_types"].to(device)
        coordinates = batch["coordinates"].to(device)
        mask = batch["mask"].to(device)
        lattice_params = batch.get("lattice_parameters")
        if lattice_params is not None:
            lattice_params = lattice_params.to(device)
        
        batch_size = atomic_types.size(0)
        mask_expanded = mask.unsqueeze(-1)
        
        # Coordinate augmentation: random periodic translation teaches the model
        # that fractional coordinates live on a torus (wrapping [0,1])
        if coordinate_augmentation:
            shift = torch.rand(batch_size, 1, 3, device=device)
            coordinates = (coordinates + shift) % 1.0
            coordinates = coordinates * mask_expanded
        
        # Sample timesteps
        t = diffusion.noise_schedule.sample_timesteps(batch_size, device)
        
        # Sample noise
        noise = torch.randn_like(coordinates)
        
        # Forward diffusion: add noise to coordinates
        noisy_coords = diffusion.q_sample(coordinates, t, noise)
        
        noisy_coords = noisy_coords * mask_expanded
        
        # Prepare property condition (classifier-free: randomly drop condition during training)
        property_condition = None
        use_condition = use_property_condition and (torch.rand(1).item() > property_dropout_prob)
        
        if use_condition:
            if "formation_energy_normalized" in batch["targets"]:
                fe_norm = batch["targets"]["formation_energy_normalized"].to(device)
            elif "formation_energy" in batch["targets"]:
                fe_norm = batch["targets"]["formation_energy"].to(device)
                # Normalize to ~[0,1] for consistency if no scaler
                fe_norm = (fe_norm - fe_norm.min()) / (fe_norm.max() - fe_norm.min() + 1e-8)
            else:
                fe_norm = None
            fe_raw = batch["targets"].get("formation_energy")
            if fe_raw is not None:
                fe_raw = fe_raw.to(device)
            if fe_norm is not None:
                if use_sign_condition and fe_raw is not None:
                    # Explicit sign conditioning: [normalized_value, is_negative] (Con-CDVAE-style discrete signal)
                    sign_bit = (fe_raw < 0).float().unsqueeze(-1)  # (batch, 1)
                    property_condition = torch.cat([fe_norm.unsqueeze(-1), sign_bit], dim=-1)  # (batch, 2)
                else:
                    property_condition = fe_norm.unsqueeze(-1)  # (batch, 1)
            if property_condition is not None and (torch.isnan(property_condition).any() or torch.isinf(property_condition).any()):
                continue
        
        # Predict noise
        predicted_noise = model(
            noisy_coords, t, atomic_types, mask,
            property_condition, lattice_params
        )
        
        # Compute noise prediction loss (MSE between predicted and actual noise)
        noise_loss = nn.MSELoss()(predicted_noise, noise)
        
        # Property prediction loss + sign-matching loss (push for correct sign, especially negative)
        property_loss = torch.tensor(0.0, device=device)
        sign_matching_loss = torch.tensor(0.0, device=device)
        if predictor_model is not None and use_condition and property_condition is not None:
            low_t_mask = (t < property_loss_max_t).float()
            if low_t_mask.sum() > 0:
                sqrt_alphas, sqrt_one_minus = diffusion.noise_schedule.get_noise_level(t)
                sqrt_alphas = sqrt_alphas.view(-1, 1, 1)
                sqrt_one_minus = sqrt_one_minus.view(-1, 1, 1)
                x0_pred = (noisy_coords - sqrt_one_minus * predicted_noise) / (sqrt_alphas + 1e-8)
                x0_pred = x0_pred * mask_expanded
                x0_pred = torch.clamp(x0_pred, -10.0, 10.0)
                x0_frac = torch.clamp(x0_pred, 0.0, 1.0) * mask_expanded
                property_predictions = predictor_model(atomic_types, x0_frac, mask, lattice_params)
                target_raw = batch["targets"]["formation_energy"].to(device)
                if "formation_energy_normalized" in batch["targets"]:
                    target_property = batch["targets"]["formation_energy_normalized"].to(device)
                elif "formation_energy" in batch["targets"]:
                    target_property = target_raw.clone()
                else:
                    target_property = None
                if target_property is not None and "formation_energy" in property_predictions:
                    pred_property = property_predictions["formation_energy"].squeeze()
                    if pred_property.dim() == 0:
                        pred_property = pred_property.unsqueeze(0)
                    loss_per_sample = (pred_property - target_property) ** 2
                    property_loss = (loss_per_sample * low_t_mask).sum() / (low_t_mask.sum() + 1e-8)
                    if sign_loss_weight > 0:
                        sign_penalty = torch.where(
                            target_raw < 0,
                            F.relu(pred_property),
                            F.relu(-pred_property)
                        )
                        sign_matching_loss = (sign_penalty * low_t_mask).sum() / (low_t_mask.sum() + 1e-8)
        
        # Total loss: noise + (capped) property + sign so auxiliary loss doesn't dominate
        aux_loss = property_loss_weight * property_loss + sign_loss_weight * sign_matching_loss
        if property_loss_cap is not None and property_loss_cap > 0:
            aux_loss = torch.clamp(aux_loss, max=property_loss_cap)
        loss = noise_loss + aux_loss
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        total_noise_loss += noise_loss.item()
        if property_loss.item() > 0:
            total_property_loss += property_loss.item()
            property_loss_count += 1
        if sign_matching_loss.item() > 0:
            total_sign_loss += sign_matching_loss.item()
    
    avg_loss = total_loss / len(dataloader)
    avg_noise_loss = total_noise_loss / len(dataloader)
    avg_property_loss = total_property_loss / property_loss_count if property_loss_count > 0 else 0.0
    avg_sign_loss = total_sign_loss / property_loss_count if property_loss_count > 0 and sign_loss_weight > 0 else 0.0
    
    return {
        "loss": avg_loss,
        "noise_loss": avg_noise_loss,
        "property_loss": avg_property_loss,
        "sign_loss": avg_sign_loss,
        "property_loss_count": property_loss_count
    }


def validate(model, diffusion, dataloader, device, use_property_condition=True, predictor_model=None, property_loss_weight=0.1, property_loss_max_t=200, use_sign_condition=False, sign_loss_weight=0.0, property_loss_cap=10.0):
    """Validate model."""
    model.eval()
    total_loss = 0.0
    total_noise_loss = 0.0
    total_property_loss = 0.0
    total_sign_loss = 0.0
    property_loss_count = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            atomic_types = batch["atomic_types"].to(device)
            coordinates = batch["coordinates"].to(device)
            mask = batch["mask"].to(device)
            lattice_params = batch.get("lattice_parameters")
            if lattice_params is not None:
                lattice_params = lattice_params.to(device)
            
            batch_size = atomic_types.size(0)
            
            t = diffusion.noise_schedule.sample_timesteps(batch_size, device)
            noise = torch.randn_like(coordinates)
            noisy_coords = diffusion.q_sample(coordinates, t, noise)
            mask_expanded = mask.unsqueeze(-1)
            noisy_coords = noisy_coords * mask_expanded
            
            # Property condition (validation: always use condition, no dropout)
            property_condition = None
            if use_property_condition:
                if "formation_energy_normalized" in batch["targets"]:
                    fe_norm = batch["targets"]["formation_energy_normalized"].to(device)
                elif "formation_energy" in batch["targets"]:
                    fe_norm = batch["targets"]["formation_energy"].to(device)
                    fe_norm = (fe_norm - fe_norm.min()) / (fe_norm.max() - fe_norm.min() + 1e-8)
                else:
                    fe_norm = None
                fe_raw = batch["targets"].get("formation_energy")
                if fe_raw is not None:
                    fe_raw = fe_raw.to(device)
                if fe_norm is not None:
                    if use_sign_condition and fe_raw is not None:
                        sign_bit = (fe_raw < 0).float().unsqueeze(-1)
                        property_condition = torch.cat([fe_norm.unsqueeze(-1), sign_bit], dim=-1)
                    else:
                        property_condition = fe_norm.unsqueeze(-1)
            
            # Predict noise
            predicted_noise = model(
                noisy_coords, t, atomic_types, mask,
                property_condition, lattice_params
            )
            
            # Compute noise loss
            noise_loss = nn.MSELoss()(predicted_noise, noise)
            
            # Property loss + sign-matching loss (same as training)
            property_loss = torch.tensor(0.0, device=device)
            sign_matching_loss = torch.tensor(0.0, device=device)
            if predictor_model is not None and use_property_condition and property_condition is not None:
                low_t_mask = (t < property_loss_max_t).float()
                if low_t_mask.sum() > 0:
                    sqrt_alphas, sqrt_one_minus = diffusion.noise_schedule.get_noise_level(t)
                    sqrt_alphas = sqrt_alphas.view(-1, 1, 1)
                    sqrt_one_minus = sqrt_one_minus.view(-1, 1, 1)
                    x0_pred = (noisy_coords - sqrt_one_minus * predicted_noise) / (sqrt_alphas + 1e-8)
                    x0_pred = x0_pred * mask_expanded
                    x0_pred = torch.clamp(x0_pred, -10.0, 10.0)
                    x0_frac = torch.clamp(x0_pred, 0.0, 1.0) * mask_expanded
                    property_predictions = predictor_model(atomic_types, x0_frac, mask, lattice_params)
                    target_raw = batch["targets"]["formation_energy"].to(device)
                    if "formation_energy_normalized" in batch["targets"]:
                        target_property = batch["targets"]["formation_energy_normalized"].to(device)
                    elif "formation_energy" in batch["targets"]:
                        target_property = target_raw.clone()
                    else:
                        target_property = None
                    if target_property is not None and "formation_energy" in property_predictions:
                        pred_property = property_predictions["formation_energy"].squeeze()
                        if pred_property.dim() == 0:
                            pred_property = pred_property.unsqueeze(0)
                        loss_per_sample = (pred_property - target_property) ** 2
                        property_loss = (loss_per_sample * low_t_mask).sum() / (low_t_mask.sum() + 1e-8)
                        if sign_loss_weight > 0:
                            sign_penalty = torch.where(
                                target_raw < 0,
                                F.relu(pred_property),
                                F.relu(-pred_property)
                            )
                            sign_matching_loss = (sign_penalty * low_t_mask).sum() / (low_t_mask.sum() + 1e-8)
            
            aux_loss = property_loss_weight * property_loss + sign_loss_weight * sign_matching_loss
            if property_loss_cap is not None and property_loss_cap > 0:
                aux_loss = torch.clamp(aux_loss, max=property_loss_cap)
            loss = noise_loss + aux_loss
            total_loss += loss.item()
            total_noise_loss += noise_loss.item()
            if property_loss.item() > 0:
                total_property_loss += property_loss.item()
                property_loss_count += 1
            if sign_matching_loss.item() > 0:
                total_sign_loss += sign_matching_loss.item()
    
    avg_loss = total_loss / len(dataloader)
    avg_noise_loss = total_noise_loss / len(dataloader)
    avg_property_loss = total_property_loss / property_loss_count if property_loss_count > 0 else 0.0
    avg_sign_loss = total_sign_loss / property_loss_count if property_loss_count > 0 and sign_loss_weight > 0 else 0.0
    
    return {
        "loss": avg_loss,
        "noise_loss": avg_noise_loss,
        "property_loss": avg_property_loss,
        "sign_loss": avg_sign_loss,
        "property_loss_count": property_loss_count
    }


def main():
    parser = argparse.ArgumentParser(description="Train E(3)-equivariant diffusion model")
    parser.add_argument("--config", type=str, default="configs/diffusion_config.yaml",
                       help="Path to config file")
    parser.add_argument("--data-dir", type=str, default="data/processed",
                       help="Directory containing feature files")
    parser.add_argument("--output-dir", type=str, default="results/diffusion",
                       help="Output directory for checkpoints and logs")
    parser.add_argument("--device", type=str, default=None,
                       help="Device: cuda | dml | cpu. Auto: cuda > dml (Qualcomm/AMD/Intel) > cpu. Use dml for Adreno GPU.")
    parser.add_argument("--batch-size", type=int, default=None,
                       help="Override config batch size (e.g. 4 or 8 for GPU stability on DirectML)")
    parser.add_argument("--reset-patience", action="store_true",
                       help="When resuming, reset early-stopping patience to 0 (e.g. after adding FiLM layers)")
    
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
    
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
        print(f"Using batch size: {config['training']['batch_size']}")
    
    # Device
    # Device: cuda > dml (Adreno/AMD/Intel on Windows) > cpu. Use --device dml for Qualcomm GPU.
    device = get_device_from_args(args.device)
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
    
    # Diffusion model
    model = E3DenoisingNetwork(**config["model"]).to(device)
    print(f"Diffusion model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Load predictor model for property prediction loss (standard or robust for V8)
    predictor_model = None
    property_loss_weight = config["training"].get("property_loss_weight", 0.1)
    property_loss_max_t = config["training"].get("property_loss_max_t", 200)
    sign_loss_weight = config["training"].get("sign_loss_weight", 0.0)
    use_robust_predictor = config["training"].get("use_robust_predictor", False)
    robust_predictor_path = Path(config["training"].get("robust_predictor_path", "results/predictor_robust_noisy/best_checkpoint.pt"))

    if use_robust_predictor and robust_predictor_path.exists():
        predictor_checkpoint_path = robust_predictor_path
        property_loss_max_t = noise_schedule.num_steps  # Property loss at all t (V8 strategy)
        print(f"Using ROBUST predictor (noisy-trained) from {predictor_checkpoint_path} -> property loss at ALL t")
    else:
        predictor_checkpoint_path = Path("results/predictor/best_checkpoint.pt")
        if use_robust_predictor:
            print(f"Robust predictor not found at {robust_predictor_path}, using standard predictor")

    if predictor_checkpoint_path.exists():
        print(f"Loading predictor model from {predictor_checkpoint_path}")
        predictor_checkpoint = torch.load(predictor_checkpoint_path, map_location="cpu")
        predictor_config = predictor_checkpoint["config"]
        model_kwargs = predictor_config.get("model", predictor_config)
        predictor_model = TransformerPredictor(**model_kwargs).to(device)
        predictor_model.load_state_dict(predictor_checkpoint["model_state_dict"])
        predictor_model.train()
        for param in predictor_model.parameters():
            param.requires_grad = False
        print(f"Predictor loaded (epoch {predictor_checkpoint.get('epoch', '?')})")
        print(f"Property loss weight: {property_loss_weight}, property_loss_max_t: {property_loss_max_t}, sign_loss_weight: {sign_loss_weight}")
    else:
        print(f"Warning: Predictor checkpoint not found at {predictor_checkpoint_path}")
        print("Training without property prediction loss")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"]
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )
    
    # Check for existing checkpoint to resume
    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0
    had_skipped_optimizer = False  # set True when we skip optimizer load; saved so next run resets patience
    latest_checkpoint_path = output_dir / "latest_checkpoint.pt"
    
    if latest_checkpoint_path.exists():
        print(f"Loading checkpoint from {latest_checkpoint_path}")
        checkpoint = torch.load(latest_checkpoint_path, map_location="cpu")
        load_result = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        if load_result.missing_keys:
            print(f"Note: loaded with strict=False; missing keys (e.g. new FiLM layers): {load_result.missing_keys[:4]}{'...' if len(load_result.missing_keys) > 4 else ''}")
        # Only load optimizer if it matches (same param count); skip if model had new params (e.g. FiLM)
        optimizer_loaded = True
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except (ValueError, KeyError):
            print("Note: skipping optimizer load (param mismatch, e.g. after adding FiLM layers); using fresh optimizer.")
            optimizer_loaded = False
            had_skipped_optimizer = True
        # Resume from the next epoch after the checkpoint
        start_epoch = checkpoint["epoch"]  # checkpoint["epoch"] is the last completed epoch
        best_val_loss = checkpoint.get("best_val_loss", checkpoint["val_metrics"]["loss"])
        patience_counter = checkpoint.get("patience_counter", 0)
        # Restore best validation loss from best checkpoint if available
        best_checkpoint_path = output_dir / "best_checkpoint.pt"
        if best_checkpoint_path.exists():
            best_ckpt = torch.load(best_checkpoint_path, map_location="cpu")
            best_val_loss = best_ckpt["val_metrics"]["loss"]
            if optimizer_loaded:
                patience_counter = start_epoch - best_ckpt["epoch"]
        if not optimizer_loaded:
            patience_counter = 0  # give new layers a full patience window
        # One-time reset: if previous run had skipped optimizer, it saved this flag so we reset patience now
        if checkpoint.get("reset_patience_next_run"):
            patience_counter = 0
            print("Note: resetting patience (previous run had new layers); full patience window this run.")
        if args.reset_patience:
            patience_counter = 0
            print("Note: --reset-patience used; patience counter reset to 0.")
        print(f"Resuming from epoch {start_epoch + 1} (checkpoint was at epoch {start_epoch})")
        print(f"Best validation loss so far: {best_val_loss:.6f}")
        print(f"Patience counter: {patience_counter}")
    
    use_property_condition = config["training"].get("use_property_condition", True)
    use_sign_condition = config["training"].get("use_sign_condition", False)
    property_dropout = config["training"].get("property_dropout", 0.25)
    phase_1_epochs = config["training"].get("phase_1_epochs")
    phase_1_property_dropout = config["training"].get("phase_1_property_dropout", 0.5)
    phase_2_property_dropout = config["training"].get("phase_2_property_dropout", 0.1)
    phase_1_property_loss_weight = config["training"].get("phase_1_property_loss_weight", 0.0)
    property_loss_cap = config["training"].get("property_loss_cap", 10.0)
    coord_aug = config["training"].get("coordinate_augmentation", False)
    if coord_aug:
        print("Coordinate augmentation enabled (random periodic translation)")
    
    for epoch in range(start_epoch, config["training"]["num_epochs"]):
        # Two-phase training (Con-CDVAE): phase 1 = high dropout (learn structure), phase 2 = low dropout (learn property)
        if phase_1_epochs is not None and epoch < phase_1_epochs:
            current_dropout = phase_1_property_dropout
            current_property_weight = phase_1_property_loss_weight
            current_sign_weight = 0.0  # no sign push in phase 1 (structure only)
            phase_label = "phase1"
        else:
            current_dropout = phase_2_property_dropout if phase_1_epochs is not None else property_dropout
            current_property_weight = property_loss_weight
            current_sign_weight = sign_loss_weight
            phase_label = "phase2" if phase_1_epochs is not None else ""
        
        print(f"\nEpoch {epoch + 1}/{config['training']['num_epochs']} {phase_label} (property_dropout={current_dropout:.2f}, property_loss_weight={current_property_weight}, sign_loss_weight={current_sign_weight})")
        
        train_metrics = train_epoch(
            model, diffusion, train_loader, optimizer, device, use_property_condition,
            predictor_model, current_property_weight, property_loss_max_t,
            property_dropout_prob=current_dropout, use_sign_condition=use_sign_condition,
            sign_loss_weight=current_sign_weight, property_loss_cap=property_loss_cap,
            coordinate_augmentation=coord_aug
        )
        sign_str = f", Sign: {train_metrics['sign_loss']:.4f}" if current_sign_weight > 0 else ""
        print(f"Train Loss: {train_metrics['loss']:.6f} (Noise: {train_metrics['noise_loss']:.6f}, Property: {train_metrics['property_loss']:.6f}{sign_str})")
        
        val_metrics = validate(
            model, diffusion, val_loader, device, use_property_condition,
            predictor_model, current_property_weight, property_loss_max_t,
            use_sign_condition=use_sign_condition, sign_loss_weight=current_sign_weight,
            property_loss_cap=property_loss_cap
        )
        sign_str_val = f", Sign: {val_metrics['sign_loss']:.4f}" if current_sign_weight > 0 else ""
        print(f"Val Loss: {val_metrics['loss']:.6f} (Noise: {val_metrics['noise_loss']:.6f}, Property: {val_metrics['property_loss']:.6f}{sign_str_val})")
        
        # Learning rate scheduling
        scheduler.step(val_metrics["loss"])
        
        # Save checkpoint (reset_patience_next_run: next load will reset patience if we had skipped optimizer this run)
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
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter,
            "reset_patience_next_run": had_skipped_optimizer,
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
