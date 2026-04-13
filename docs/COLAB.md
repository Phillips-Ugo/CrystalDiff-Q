# Running CrystalDiff-Q on Google Colab (GPU)

Colab gives you a free **NVIDIA T4 GPU** with CUDA so training (including DRaFT) runs without "GPU suspended" issues.

## Quick start

1. **Open the notebook in Colab**
   - Upload `notebooks/colab_train.ipynb` to [Google Colab](https://colab.research.google.com/), or
   - If the project is in Drive: open Drive → open `colab_train.ipynb` with Colab.

2. **Enable GPU**
   - Menu: **Runtime → Change runtime type**
   - **Hardware accelerator**: **T4 GPU** (or any GPU).
   - Save.

3. **Get your code and data into Colab**

   **Option A – Use Google Drive**
   - Copy your whole project folder (CrystalDiff-Q) into Google Drive.
   - In the notebook, set:
     - `PROJECT_IN_DRIVE = '/content/drive/MyDrive/CrystalDiff-Q'`  
     (path can differ; use the path where your project is in Drive).
   - Run the Drive mount cell, then the “Get project code and data” cell.  
   - Put `data/processed/` (with `train_features.pt`, `val_features.pt`, `scaler_info.json`) in the same project folder on Drive, or copy that folder into the project after copying.

   **Option B – Upload a zip**
   - On your PC: zip the project (include `data/processed/` if you have it).
   - In Colab: **File → Upload to session storage** and upload the zip.
   - In the notebook, run something like:
     ```python
     !unzip -o /content/CrystalDiff-Q.zip -d /content
     # If the zip contains a single root folder:
     !mv /content/CrystalDiff-Q-*/* /content/CrystalDiff-Q/ 2>/dev/null
     ```
   - Set `WORK_DIR = '/content/CrystalDiff-Q'` (or wherever the code ended up) and use that in the next cells.

   **Option C – Clone from GitHub**
   - If the repo is public, set `GITHUB_URL = 'https://github.com/yourusername/CrystalDiff-Q.git'` and run the clone cell.

4. **Install dependencies**
   - Run the install cell. Colab already has PyTorch with CUDA; the notebook installs pymatgen, e3nn, torch-geometric (pyg), etc. **Do not** install `torch-directml` on Colab.

5. **Run the training cells in order**
   - Train predictor → train diffusion → DRaFT finetune → generate candidates.  
   - All use `--device cuda` so they run on the Colab GPU.

6. **Save results**
   - Run the last cell to copy `results/` to Google Drive (optional), or download the `results` folder from the Colab file browser before the runtime is recycled.

## Data you need

Under `data/processed/` you must have:

- `train_features.pt`
- `val_features.pt`
- `scaler_info.json`

If you already ran preprocessing on your PC, copy this folder to Drive or into the zip you upload.

## Colab limits

- Free runtimes disconnect after a while (e.g. ~90 minutes) and can be recycled when idle.
- For long runs, use **Runtime → Change runtime type** and consider **High-RAM** if you hit OOM.
- Saving checkpoints to Drive (last notebook cell) avoids losing work when the runtime goes away.

## If something fails

- **“No module named …”**: Run the install cell again; for `torch_geometric` you may need:
  ```bash
  !pip install torch-geometric
  ```
- **CUDA out of memory**: Reduce batch size in the notebook (e.g. `--batch-size 8` for predictor, `--batch-size 4` for diffusion/DRaFT).
- **Data not found**: Check `DATA_DIR` and that `train_features.pt`, `val_features.pt`, and `scaler_info.json` are present under `data/processed/`.
