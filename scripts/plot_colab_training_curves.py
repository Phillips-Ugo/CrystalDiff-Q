#!/usr/bin/env python3
"""
Plot training curves from Colab stdout data saved as CSV under results/training_curves/.

Outputs (PDF + PNG, publication-friendly):
  - pub_train_01_predictor.pdf
  - pub_train_02_diffusion.pdf
  - pub_train_03_draft.pdf

Also copies into papers/ieee_crystaldiffq/Crystall_diff_results/ when that folder exists.

Source logs: Colab Mar 16--17, 2026 (predictor 81 epochs, diffusion v11 98 epochs, DRaFT 20 epochs).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CURVES = ROOT / "results" / "training_curves"
PAPER_FIG = ROOT / "papers" / "ieee_crystaldiffq" / "Crystall_diff_results"

W_DC = 7.16
H = 2.6

RC = {
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Times", "serif"],
    "axes.linewidth": 1.0,
    "lines.linewidth": 1.4,
}


def save_pub(fig: plt.Figure, stem: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png"):
        p = out_dir / f"{stem}{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.03)
        print("Wrote", p)
    if PAPER_FIG.is_dir():
        for ext in (".pdf", ".png"):
            shutil.copy2(out_dir / f"{stem}{ext}", PAPER_FIG / f"{stem}{ext}")
        print("Copied to", PAPER_FIG)


def plot_predictor(out_dir: Path) -> None:
    df = pd.read_csv(CURVES / "colab_predictor_mar2026.csv")
    plt.rcParams.update(RC)
    fig, ax1 = plt.subplots(figsize=(W_DC, H), layout="constrained")
    ax1.plot(df["epoch"], df["train_loss"], color="#0072B2", label="Train loss")
    ax1.plot(df["epoch"], df["val_loss"], color="#E69F00", label="Val loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("MSE loss (norm.\ targets)")
    ax1.set_title("Transformer surrogate training (early stop at best val)")
    ax1.grid(True, alpha=0.35)
    ax1.legend(loc="upper right")

    ax2 = ax1.twinx()
    ax2.plot(
        df["epoch"],
        df["val_formation_energy_mae"],
        color="#009E73",
        ls="--",
        label="Val FE MAE (eV/atom)",
    )
    ax2.set_ylabel("Val FE MAE (eV/atom)")
    ax2.legend(loc="center right")

    save_pub(fig, "pub_train_01_predictor", out_dir)
    plt.close(fig)


def plot_diffusion(out_dir: Path) -> None:
    df = pd.read_csv(CURVES / "colab_diffusion_v11_noise_mar2026.csv")
    plt.rcParams.update(RC)
    fig, ax = plt.subplots(figsize=(W_DC, H), layout="constrained")
    p1 = df["phase"] == 1
    p2 = df["phase"] == 2
    ax.plot(df.loc[p1, "epoch"], df.loc[p1, "val_noise_loss"], color="#0072B2", label="Val noise loss (phase 1)")
    ax.plot(df.loc[p2, "epoch"], df.loc[p2, "val_noise_loss"], color="#D55E00", label="Val noise loss (phase 2)")
    ax.axvline(80.5, color="0.5", ls=":", lw=1.2, label="Phase 1 $\\to$ 2")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Noise MSE")
    ax.set_title("Diffusion training (v11): validation noise loss; best checkpoint epoch 58")
    ax.grid(True, alpha=0.35)
    ax.legend(loc="upper right", fontsize=7)
    save_pub(fig, "pub_train_02_diffusion", out_dir)
    plt.close(fig)


def plot_draft(out_dir: Path) -> None:
    df = pd.read_csv(CURVES / "colab_draft_mar2026.csv")
    plt.rcParams.update(RC)
    fig, ax = plt.subplots(figsize=(W_DC, H * 0.85), layout="constrained")
    ax.plot(df["epoch"], df["reward"], color="#CC79A7", marker="o", ms=4, label="Mean batch reward")
    ax.set_xlabel("DRaFT epoch")
    ax.set_ylabel("Reward")
    ax.set_title("DRaFT fine-tuning (best reward {:.4f} at epoch {})".format(df["reward"].max(), int(df.loc[df["reward"].idxmax(), "epoch"])))
    ax.grid(True, alpha=0.35)
    ax.legend(loc="lower right")
    save_pub(fig, "pub_train_03_draft", out_dir)
    plt.close(fig)


def main() -> int:
    if not CURVES.is_dir():
        print("Missing folder:", CURVES, file=sys.stderr)
        return 1
    out_dir = CURVES
    plot_predictor(out_dir)
    plot_diffusion(out_dir)
    plot_draft(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
