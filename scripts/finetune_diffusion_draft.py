"""
DRaFT-style fine-tuning: backpropagate property reward through the last K
deterministic denoising steps to align the diffusion model with target properties.
See docs/RESEARCH_BETTER_TRAINING_STRATEGIES.md and "Directly Fine-Tuning
Diffusion Models on Differentiable Rewards" (Clark et al., ICLR 2024).
"""

import argparse
import json
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

from models.diffusion.diffusion_model import DiffusionProcess, NoiseSchedule
from models.diffusion.e3_network import E3DenoisingNetwork
from models.predictor.transformer_predictor import TransformerPredictor
from scripts.train_predictor import CrystalDataset, collate_fn
from device_utils import get_device_from_args


def normalize_property_training_consistent(value: float, scaler_info: dict, key: str = "formation_energy") -> float:
    """Normalize using same formula as training: (value - mean) / std only. Use for conditioning and reward."""
    if not scaler_info or key not in scaler_info:
        return value
    scaler = scaler_info[key]
    if scaler.get("type") != "standardization" or "mean" not in scaler or "std" not in scaler:
        return value
    mean, std = scaler["mean"], scaler["std"]
    if std == 0:
        return 0.0
    return (value - mean) / std


def run_draft_epoch(
    diffusion_model,
    diffusion_process,
    predictor_model,
    dataloader,
    optimizer,
    device,
    scaler_info,
    K_steps=40,
    guidance_scale=15.0,
    reward_scale=1.0,
    property_dim=1,
    sign_bonus_weight=0.0,
):
    """One epoch of DRaFT-K: last K deterministic steps, reward = -|pred - target| + sign_bonus * sign_match."""
    diffusion_model.train()
    predictor_model.eval()
    total_reward = 0.0
    total_loss = 0.0
    n_batches = 0
    num_steps = diffusion_process.noise_schedule.num_steps

    for batch in tqdm(dataloader, desc="DRaFT"):
        atomic_types = batch["atomic_types"].to(device)
        coordinates = batch["coordinates"].to(device)
        mask = batch["mask"].to(device)
        lattice_params = batch.get("lattice_parameters")
        if lattice_params is not None:
            lattice_params = lattice_params.to(device)
        batch_size = atomic_types.size(0)
        mask_expanded = mask.unsqueeze(-1)

        # Target: formation energy (use normalized for condition, raw for reward)
        if "formation_energy_normalized" in batch["targets"]:
            target_raw = batch["targets"]["formation_energy"].to(device)
            target_normalized = batch["targets"]["formation_energy_normalized"].to(device)
        else:
            target_raw = batch["targets"]["formation_energy"].to(device)
            target_normalized = target_raw.clone()
            if scaler_info and "formation_energy" in scaler_info:
                for i in range(batch_size):
                    target_normalized[i] = normalize_property_training_consistent(
                        target_raw[i].item(), scaler_info, "formation_energy"
                    )

        # Sign conditioning: if model expects (batch, 2), append sign bit
        if property_dim >= 2:
            sign_bit = (target_raw < 0).float().unsqueeze(-1)  # (batch, 1)
            property_condition = torch.cat([target_normalized.unsqueeze(-1), sign_bit], dim=-1)  # (batch, 2)
        else:
            property_condition = target_normalized.unsqueeze(-1)  # (batch, 1)

        # Start from noised real data at t = K (DRaFT-K: only last K steps)
        t_start = min(K_steps, num_steps - 1)
        t_tensor = torch.full((batch_size,), t_start, device=device, dtype=torch.long)
        noise = torch.randn_like(coordinates, device=device)
        xt = diffusion_process.q_sample(coordinates, t_tensor, noise)
        xt = xt * mask_expanded

        # K deterministic denoising steps (differentiable)
        for step in range(t_start, 0, -1):
            t = torch.full((batch_size,), step, device=device, dtype=torch.long)
            xt = diffusion_process.p_sample_deterministic(
                diffusion_model,
                xt,
                t,
                atomic_types,
                mask,
                property_condition,
                lattice_params,
                guidance_scale=guidance_scale,
            )

        # xt is now x0 after the last step (t=1 -> t=0)
        x0_pred = xt
        x0_pred = torch.clamp(x0_pred, -10.0, 10.0)
        # Clamp to [0,1] fractional coords before feeding to predictor
        x0_frac = torch.clamp(x0_pred, 0.0, 1.0) * mask_expanded

        pred_out = predictor_model(atomic_types, x0_frac, mask, lattice_params)
        pred_prop = pred_out["formation_energy"].squeeze()
        if pred_prop.dim() == 0:
            pred_prop = pred_prop.unsqueeze(0)
        # Reward = -|pred_norm - target_norm|; both in normalized space
        reward_per_sample = -torch.abs(pred_prop - target_normalized)
        reward = reward_per_sample.mean()
        # Sign-match bonus: extra reward when pred and target have the same sign (helps negative-FE targets)
        if sign_bonus_weight > 0 and scaler_info and "formation_energy" in scaler_info:
            mean = scaler_info["formation_energy"]["mean"]
            std = scaler_info["formation_energy"]["std"]
            pred_raw = mean + std * pred_prop
            sign_match = ((pred_raw < 0) == (target_raw < 0)).float()
            reward = reward + sign_bonus_weight * sign_match.mean()
        loss = -reward_scale * reward

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(diffusion_model.parameters(), max_norm=1.0)
        optimizer.step()

        total_reward += reward.item()
        total_loss += loss.item()
        n_batches += 1

    return {"reward": total_reward / max(n_batches, 1), "loss": total_loss / max(n_batches, 1)}


def main():
    parser = argparse.ArgumentParser(description="DRaFT-style fine-tune diffusion on property reward")
    parser.add_argument("--diffusion-checkpoint", type=str, default="results/diffusion_v8_robust_predictor/best_checkpoint.pt",
                        help="Path to diffusion checkpoint (V7/V8)")
    parser.add_argument("--predictor-checkpoint", type=str, default="results/predictor/best_checkpoint.pt",
                        help="Path to predictor checkpoint")
    parser.add_argument("--data-dir", type=str, default="data/processed")
    parser.add_argument("--output-dir", type=str, default="results/diffusion_draft")
    parser.add_argument("--K", type=int, default=40, help="Number of denoising steps to backprop through (DRaFT-K)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--guidance-scale", type=float, default=15.0)
    parser.add_argument("--reward-scale", type=float, default=1.0)
    parser.add_argument("--sign-bonus", type=float, default=2.0,
                        help="Extra reward when pred and target have same sign (helps negative-FE targets). Default 2.0; use 0 to disable.")
    parser.add_argument("--device", type=str, default=None,
                        help="Device: cuda | dml | cpu. Auto: cuda > dml (Qualcomm/AMD/Intel) > cpu.")
    args = parser.parse_args()

    # Device: cuda > dml (Adreno/AMD/Intel on Windows) > cpu. Use --device dml for Qualcomm GPU.
    device = get_device_from_args(args.device)
    # DML (DirectML) often hits "GPU suspended" on long backward; use very small K and batch.
    dml_device = getattr(device, "type", None) == "privateuseone" or "dml" in str(device).lower()
    if dml_device:
        args.K = min(args.K, 4)
        args.batch_size = min(args.batch_size, 2)
        print(f"DML detected: using K={args.K}, batch_size={args.batch_size} to reduce GPU timeout risk.")
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load diffusion
    ckpt_path = Path(args.diffusion_checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Diffusion checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    config = ckpt.get("config", {})
    noise_schedule = NoiseSchedule(**config["noise_schedule"])
    diffusion_process = DiffusionProcess(noise_schedule)
    diffusion_model = E3DenoisingNetwork(**config["model"]).to(device)
    diffusion_model.load_state_dict(ckpt["model_state_dict"], strict=False)
    print(f"Loaded diffusion from {ckpt_path}")

    # Load predictor (frozen)
    pred_ckpt = torch.load(args.predictor_checkpoint, map_location="cpu")
    pred_config = pred_ckpt.get("config", {})
    model_kwargs = pred_config.get("model", pred_config)
    predictor_model = TransformerPredictor(**model_kwargs).to(device)
    predictor_model.load_state_dict(pred_ckpt["model_state_dict"])
    predictor_model.eval()
    for p in predictor_model.parameters():
        p.requires_grad = False
    print(f"Loaded predictor from {args.predictor_checkpoint}")

    # Scaler for property normalization
    scaler_info = None
    scaler_path = data_dir / "scaler_info.json"
    if scaler_path.exists():
        with open(scaler_path) as f:
            scaler_info = json.load(f)
        print(f"Loaded scaler from {scaler_path}")

    # Data
    train_dataset = CrystalDataset(data_dir / "train_features.pt")
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )

    optimizer = torch.optim.AdamW(diffusion_model.parameters(), lr=args.lr, weight_decay=1e-5)
    best_reward = -float("inf")

    for epoch in range(args.epochs):
        property_dim = config.get("model", {}).get("property_dim", 1)
        metrics = run_draft_epoch(
            diffusion_model,
            diffusion_process,
            predictor_model,
            train_loader,
            optimizer,
            device,
            scaler_info,
            K_steps=args.K,
            guidance_scale=args.guidance_scale,
            reward_scale=args.reward_scale,
            property_dim=property_dim,
            sign_bonus_weight=args.sign_bonus,
        )
        print(f"Epoch {epoch + 1}/{args.epochs}  reward={metrics['reward']:.6f}  loss={metrics['loss']:.6f}")

        save_ckpt = {
            "epoch": epoch + 1,
            "model_state_dict": diffusion_model.state_dict(),
            "config": config,
            "draft_config": {
                "K": args.K,
                "guidance_scale": args.guidance_scale,
                "reward_scale": args.reward_scale,
                "sign_bonus": args.sign_bonus,
            },
            "metrics": metrics,
        }
        torch.save(save_ckpt, output_dir / "latest_checkpoint.pt")
        if metrics["reward"] > best_reward:
            best_reward = metrics["reward"]
            torch.save(save_ckpt, output_dir / "best_checkpoint.pt")
            print("  [best] saved")

    print(f"\nDRaFT fine-tuning done. Best reward: {best_reward:.6f}")
    print(f"Checkpoints: {output_dir}")


if __name__ == "__main__":
    main()
