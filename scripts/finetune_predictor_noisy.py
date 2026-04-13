"""
Fine-tune the property predictor on noised coordinates so it remains reliable
when used during diffusion training (where x0_pred is noisy at high t).
This enables property loss at all timesteps (V8 strategy).
"""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm

from models.predictor.transformer_predictor import TransformerPredictor, PropertyLoss
from scripts.train_predictor import CrystalDataset, collate_fn, compute_metrics


class NoisyCrystalDataset(Dataset):
    """Wraps crystal dataset and adds Gaussian noise to coordinates to mimic diffusion x0_pred error."""

    def __init__(self, base_dataset: CrystalDataset, noise_prob: float = 0.6,
                 noise_scale_min: float = 0.05, noise_scale_max: float = 1.2):
        self.base = base_dataset
        self.noise_prob = noise_prob
        self.noise_scale_min = noise_scale_min
        self.noise_scale_max = noise_scale_max

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        sample = self.base[idx]
        coords = sample["coordinates"].clone()
        mask = sample["mask"]

        if np.random.rand() < self.noise_prob:
            scale = np.random.uniform(self.noise_scale_min, self.noise_scale_max)
            noise = torch.randn_like(coords) * scale
            coords = coords + noise
        sample["coordinates"] = coords
        return sample


def train_epoch(model, dataloader, criterion, optimizer, device, use_normalized=True):
    model.train()
    total_loss = 0.0
    all_predictions = {}
    all_targets = {}

    for batch in tqdm(dataloader, desc="Training"):
        atomic_types = batch["atomic_types"].to(device)
        coordinates = batch["coordinates"].to(device)
        mask = batch["mask"].to(device)
        lattice_params = batch.get("lattice_parameters")
        if lattice_params is not None:
            lattice_params = lattice_params.to(device)

        targets = {}
        for key, value in batch["targets"].items():
            if use_normalized and "normalized" in key:
                prop_name = key.replace("_normalized", "")
                targets[prop_name] = value.to(device)
            elif not use_normalized and "normalized" not in key:
                targets[key] = value.to(device)

        predictions = model(atomic_types, coordinates, mask, lattice_params)
        loss = criterion(predictions, targets)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        for key in predictions.keys():
            if key not in all_predictions:
                all_predictions[key] = []
                all_targets[key] = []
            all_predictions[key].append(predictions[key].detach())
            all_targets[key].append(targets[key])

    avg_loss = total_loss / len(dataloader)
    for key in all_predictions.keys():
        all_predictions[key] = torch.cat(all_predictions[key])
        all_targets[key] = torch.cat(all_targets[key])
    metrics = compute_metrics(all_predictions, all_targets)
    metrics["loss"] = avg_loss
    return metrics


def validate(model, dataloader, criterion, device, use_normalized=True):
    model.eval()
    total_loss = 0.0
    all_predictions = {}
    all_targets = {}

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            atomic_types = batch["atomic_types"].to(device)
            coordinates = batch["coordinates"].to(device)
            mask = batch["mask"].to(device)
            lattice_params = batch.get("lattice_parameters")
            if lattice_params is not None:
                lattice_params = lattice_params.to(device)

            targets = {}
            for key, value in batch["targets"].items():
                if use_normalized and "normalized" in key:
                    prop_name = key.replace("_normalized", "")
                    targets[prop_name] = value.to(device)
                elif not use_normalized and "normalized" not in key:
                    targets[key] = value.to(device)

            predictions = model(atomic_types, coordinates, mask, lattice_params)
            loss = criterion(predictions, targets)
            total_loss += loss.item()
            for key in predictions.keys():
                if key not in all_predictions:
                    all_predictions[key] = []
                    all_targets[key] = []
                all_predictions[key].append(predictions[key])
                all_targets[key].append(targets[key])

    avg_loss = total_loss / len(dataloader)
    for key in all_predictions.keys():
        all_predictions[key] = torch.cat(all_predictions[key])
        all_targets[key] = torch.cat(all_targets[key])
    metrics = compute_metrics(all_predictions, all_targets)
    metrics["loss"] = avg_loss
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Fine-tune predictor on noised coordinates (robust predictor for V8)")
    parser.add_argument("--predictor-checkpoint", type=str, default="results/predictor/best_checkpoint.pt",
                        help="Path to existing predictor checkpoint")
    parser.add_argument("--data-dir", type=str, default="data/processed",
                        help="Directory containing train/val features")
    parser.add_argument("--output-dir", type=str, default="results/predictor_robust_noisy",
                        help="Output directory for robust predictor")
    parser.add_argument("--epochs", type=int, default=15,
                        help="Fine-tuning epochs")
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="Learning rate for fine-tuning")
    parser.add_argument("--noise-prob", type=float, default=0.6,
                        help="Probability of adding noise to coords in each sample")
    parser.add_argument("--noise-scale-min", type=float, default=0.05)
    parser.add_argument("--noise-scale-max", type=float, default=1.2)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load base predictor
    ckpt_path = Path(args.predictor_checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Predictor checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    config = ckpt.get("config", {})
    if "model" not in config:
        config = {"model": config}
    model_config = config["model"] if "model" in config else config

    model = TransformerPredictor(**model_config).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"Loaded predictor from {ckpt_path} (epoch {ckpt.get('epoch', '?')})")
    print(f"Fine-tuning on noised coords (noise_prob={args.noise_prob}, scale=[{args.noise_scale_min}, {args.noise_scale_max}])")

    # Datasets with noised coords
    base_train = CrystalDataset(data_dir / "train_features.pt")
    base_val = CrystalDataset(data_dir / "val_features.pt")
    train_dataset = NoisyCrystalDataset(
        base_train, noise_prob=args.noise_prob,
        noise_scale_min=args.noise_scale_min, noise_scale_max=args.noise_scale_max
    )
    val_dataset = NoisyCrystalDataset(
        base_val, noise_prob=0.5, noise_scale_min=0.05, noise_scale_max=1.0
    )

    train_loader = DataLoader(
        train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=0
    )

    criterion = PropertyLoss(loss_type="mae")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    use_normalized = True

    best_val_loss = float("inf")
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, use_normalized)
        print(f"Train Loss: {train_metrics['loss']:.6f}")
        val_metrics = validate(model, val_loader, criterion, device, use_normalized)
        print(f"Val Loss: {val_metrics['loss']:.6f}")
        scheduler.step(val_metrics["loss"])

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "config": ckpt.get("config", config),
            "val_metrics": val_metrics,
        }
        torch.save(checkpoint, output_dir / "latest_checkpoint.pt")
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(checkpoint, output_dir / "best_checkpoint.pt")
            print("New best saved.")

    print(f"\nFine-tuning complete. Best val loss: {best_val_loss:.6f}")
    print(f"Robust predictor saved to {output_dir / 'best_checkpoint.pt'}")
    print("Use this checkpoint for V8 diffusion training (property loss at all t).")


if __name__ == "__main__":
    main()
