#!/usr/bin/env python3
"""
Copy CrystalDiff-Q training/generation outputs to Google Drive (Colab).

Usage (Colab, after mounting Drive):
  %cd /content/CrystalDiff-Q
  !python scripts/save_results_to_drive.py

Optional:
  python scripts/save_results_to_drive.py --work-dir /content/CrystalDiff-Q \\
      --drive-dir "/content/drive/MyDrive/CrystalDiff-Q_results" --full-results

Set CRYSTALDIFF_WORK_DIR if you omit --work-dir (defaults to /content/CrystalDiff-Q).
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Backup results to Google Drive")
    parser.add_argument(
        "--work-dir",
        default=os.environ.get("CRYSTALDIFF_WORK_DIR", "/content/CrystalDiff-Q"),
        help="Project root (contains results/)",
    )
    parser.add_argument(
        "--drive-dir",
        default="/content/drive/MyDrive/CrystalDiff-Q_results",
        help="Destination folder on mounted Drive",
    )
    parser.add_argument(
        "--full-results",
        action="store_true",
        help="Also copy entire results/ tree to <drive-dir>/results_snapshot",
    )
    args = parser.parse_args()

    work_dir = os.path.abspath(args.work_dir)
    drive_save = os.path.abspath(args.drive_dir)
    results_root = os.path.join(work_dir, "results")

    if drive_save.startswith("/content/drive") and not os.path.isdir("/content/drive/MyDrive"):
        print(
            "ERROR: Google Drive does not appear mounted.\n"
            "Run: from google.colab import drive; drive.mount('/content/drive')",
            file=sys.stderr,
        )
        return 1

    os.makedirs(drive_save, exist_ok=True)

    dirs_to_save = ["diffusion_v11", "diffusion_v11_draft", "predictor"]
    for g in glob.glob(os.path.join(results_root, "generated_v11*")):
        dirs_to_save.append(os.path.basename(g))

    saved_dirs = 0
    for d in dirs_to_save:
        src = os.path.join(results_root, d)
        dst = os.path.join(drive_save, d)
        if os.path.exists(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
            print(f"Saved directory: {d}")
            saved_dirs += 1

    loose_files = [
        "evaluation_report_v11.json",
        "compositional_novelty_v11.json",
        "structural_novelty_v11.json",
    ]
    for f in loose_files:
        src = os.path.join(results_root, f)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(drive_save, f))
            print(f"Saved file: {f}")

    pub_saved = 0
    for path in glob.glob(os.path.join(results_root, "pub_v11_*")):
        if path.endswith(".pdf") or path.endswith(".png"):
            shutil.copy2(path, os.path.join(drive_save, os.path.basename(path)))
            print(f"Saved figure: {os.path.basename(path)}")
            pub_saved += 1

    if args.full_results and os.path.isdir(results_root):
        snap = os.path.join(drive_save, "results_snapshot")
        shutil.copytree(results_root, snap, dirs_exist_ok=True)
        print(f"Saved full tree: results_snapshot/")

    print(f"\nDone. Destination: {drive_save}")
    print(f"  (directories copied: {saved_dirs}, publication assets: {pub_saved})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
