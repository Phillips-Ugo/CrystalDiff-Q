"""
Layer 1 data audit: formation energy distribution in processed data.
Reports scaler params, raw FE min/max/mean/std, fraction negative, and binned counts.
Usage: python scripts/audit_formation_energy_data.py
"""

import json
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
data_dir = project_root / "data" / "processed"


def main():
    # Load scaler
    scaler_path = data_dir / "scaler_info.json"
    if not scaler_path.exists():
        print(f"ERROR: {scaler_path} not found")
        sys.exit(1)
    with open(scaler_path) as f:
        scaler_info = json.load(f)
    fe_scaler = scaler_info.get("formation_energy", {})
    fe_mean = fe_scaler.get("mean")
    fe_std = fe_scaler.get("std")
    print("=== Scaler (data/processed/scaler_info.json) ===")
    print(f"  formation_energy: type={fe_scaler.get('type')}, mean={fe_mean}, std={fe_std}")

    # Load train metadata
    train_path = data_dir / "train_metadata.json"
    if not train_path.exists():
        print(f"ERROR: {train_path} not found")
        sys.exit(1)
    with open(train_path) as f:
        meta_list = json.load(f)

    # Extract raw formation energies
    key = "formation_energy_per_atom"
    fe_list = [m[key] for m in meta_list if m.get(key) is not None]
    if not fe_list:
        print("ERROR: No formation_energy_per_atom in train metadata")
        sys.exit(1)

    import numpy as np
    fe = np.array(fe_list)
    n = len(fe)
    n_neg = (fe < 0).sum()
    print("\n=== Train formation energy (raw) ===")
    print(f"  count:     {n}")
    print(f"  min:       {fe.min():.6f}")
    print(f"  max:       {fe.max():.6f}")
    print(f"  mean:      {fe.mean():.6f}")
    print(f"  std:       {fe.std():.6f}")
    print(f"  fraction < 0: {n_neg}/{n} ({100.0 * n_neg / n:.2f}%)")

    # Bins
    bins = [(-float("inf"), -1), (-1, 0), (0, 1), (1, float("inf"))]
    print("\n=== Bins (raw) ===")
    for lo, hi in bins:
        if lo == -float("inf"):
            count = (fe < hi).sum()
            label = f"< {hi}"
        elif hi == float("inf"):
            count = (fe >= lo).sum()
            label = f">= {lo}"
        else:
            count = ((fe >= lo) & (fe < hi)).sum()
            label = f"[{lo}, {hi})"
        print(f"  {label}: {count} ({100.0 * count / n:.1f}%)")

    # Summary for plan
    print("\n=== Summary ===")
    if fe_mean is not None and fe_std is not None:
        norm_neg15 = (-1.5 - fe_mean) / fe_std
        print(f"  Raw -1.5 -> normalized: {norm_neg15:.4f}")
    print(f"  Training data has {n_neg} negative formation energies ({100.0 * n_neg / n:.1f}%).")


if __name__ == "__main__":
    main()
