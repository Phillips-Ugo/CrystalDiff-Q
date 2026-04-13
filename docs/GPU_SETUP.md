# Using GPU / NPU (Qualcomm Adreno, Snapdragon X Elite, AMD, Intel)

PyTorch does not support **Qualcomm Adreno** or **Snapdragon NPU** via CUDA (CUDA is NVIDIA-only). On Windows you can use **DirectML** so that the Adreno GPU is used for training and generation.

## 1. Install DirectML backend

From the project root:

```powershell
pip install torch-directml
```

- Requires **Windows 10** (build 16299+) or **Windows 11**.
- Uses any **DirectX 12** GPU (Qualcomm Adreno, AMD, Intel, or NVIDIA).
- Compatible with PyTorch up to 2.3.x; check [torch-directml on PyPI](https://pypi.org/project/torch-directml/) for current support.

## 2. Ensure the GPU is used on Windows

**Always pass `--device dml`** so the script uses the Adreno GPU and does not fall back to CPU:

```powershell
python scripts/train_predictor.py --device dml ...
python scripts/train_diffusion.py --config configs/diffusion_config.yaml --device dml ...
python scripts/finetune_diffusion_draft.py ... --device dml
python scripts/generate_candidates.py ... --device dml
```

**Check that the GPU is selected:** at startup you should see:

```text
Using device: privateuseone:0
```

If you see `Using device: cpu`, either `torch-directml` is not installed or you did not pass `--device dml`.

**Quick check that DirectML is available:**

```powershell
python -c "from device_utils import get_device; d=get_device('dml'); print('Device:', d)"
```

If this prints `Device: cpu`, install with `pip install torch-directml` and run again.

## 3. Use the GPU automatically (without --device)

If you **omit** `--device`, scripts auto-select in this order:

1. **CUDA** (NVIDIA GPU)
2. **DirectML** (if `torch-directml` is installed)
3. **CPU**

On a machine with no NVIDIA GPU but with Adreno, auto will pick DirectML. To **guarantee** the GPU on Windows, use `--device dml` explicitly.

## 4. Force a specific device (optional)

- **Use Adreno / DirectML only:**  
  `--device dml`
- **Use CPU only:**  
  `--device cpu`
- **Use NVIDIA GPU only:**  
  `--device cuda`

Examples:

```powershell
python scripts/train_predictor.py --device dml
python scripts/train_diffusion.py --config configs/diffusion_config.yaml --device dml
python scripts/finetune_diffusion_draft.py --diffusion-checkpoint results/diffusion_rerun/best_checkpoint.pt --device dml
python scripts/generate_candidates.py --predictor-checkpoint results/predictor/best_checkpoint.pt --diffusion-checkpoint results/diffusion_draft/best_checkpoint.pt --target-value -1.5 --num-candidates 10 --device dml
```

## 5. Snapdragon X Elite NPU (Copilot+ PCs)

As of 2024, DirectML can target the **Qualcomm Hexagon NPU** on Snapdragon X Elite (e.g. Copilot+ PCs) via DirectML 1.15.4+ and ONNX Runtime. This project uses **PyTorch + DirectML** for the **GPU** (Adreno). Using the NPU would require an ONNX export path and is not set up in this repo; for now, using the Adreno GPU via `torch-directml` is the way to get acceleration on your machine.

## 6. Checkpoint loading with DirectML

Checkpoints are loaded with `map_location="cpu"` so they work with DirectML. Models are then moved to the selected device (e.g. `.to(dml)`). You do not need to do anything; this is handled in the scripts.

## 7. "GPU device suspended" or "device removed" on Windows

If training starts then crashes with **"The GPU device instance has been suspended"** or **"device removed"**, Windows or the driver reset the GPU (often due to a long-running or heavy workload). Try:

1. **Power:** Plug in, set power plan to **High performance** (Settings → System → Power).
2. **Drivers:** Update **Windows** and **Qualcomm Adreno / graphics** drivers (Windows Update or manufacturer).
3. **Reduce load:** Use a smaller batch so each step is shorter:
   ```powershell
   python scripts/finetune_diffusion_draft.py ... --device dml --batch-size 4
   python scripts/train_diffusion.py --config configs/diffusion_config.yaml --device dml --batch-size 8
   python scripts/train_predictor.py --device dml --batch-size 16
   python scripts/generate_candidates.py ... --device dml --batch-size 8
   ```
   DRaFT defaults to batch 8; diffusion/generation scripts support `--batch-size` to override config or default.
4. **Optional – increase GPU timeout (TDR):** Windows resets the GPU if a kernel runs too long (default ~2 s). **Only if you are comfortable editing the registry:**
   - Open **Registry Editor** (run `regedit`).
   - Go to `HKEY_LOCAL_MACHINE\System\CurrentControlSet\Control\GraphicsDrivers`.
   - Create or set **DWORD** `TdrDelay` to e.g. **60** (seconds). Reboot.
   - Revert or remove `TdrDelay` when you are done if you want the default behavior back.

If it still crashes, run with **`--device cpu`** so training completes; it will be slower but stable.

**DRaFT finetune on GPU:** When you use `--device dml`, the script automatically uses **K=4** and **batch_size=2** to shorten the backward pass and reduce "GPU suspended" timeouts. Try:
```powershell
python scripts/finetune_diffusion_draft.py --diffusion-checkpoint results/diffusion/best_checkpoint.pt --device dml
```
If it still suspends, either **increase the GPU timeout (TDR)** as in step 4 above, or run DRaFT on CPU:
```powershell
python scripts/finetune_diffusion_draft.py ... --device cpu --batch-size 4
```
You can still use `--device dml` for training the predictor, diffusion, and for generation.

## 8. If something else fails

- Install the latest **Windows and GPU drivers** (Qualcomm/AMD/Intel).
- Confirm DirectML sees the GPU:
  ```powershell
  python -c "import torch_directml; d=torch_directml.device(); print('DirectML:', d)"
  ```
- If you get errors with `torch-directml`, try training with `--device cpu` to confirm the script runs.
