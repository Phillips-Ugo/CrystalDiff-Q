# What's Next – Property-Guided Crystal Generation

## Current Status

- **V7 trained**: 58 epochs, best val loss 17.86. Checkpoint: `results/diffusion_v7_low_t_property_loss/best_checkpoint.pt`
- **V7 test (default guidance)**: Target -1.5 eV/atom → **0% sign match** (all 10 predictions positive, ~1.3–1.8 eV/atom).
- **V7 strong-guidance** (`results/test_v7_strong_guidance`): 6 candidates, target -1.5 → **0% sign match** (all predictions positive, 1.27–2.39 eV/atom).
- **V8** (`results/test_v8_neg15`): 7 candidates, target -1.5 → **0% sign match** (all predictions positive, 1.55–2.46 eV/atom).
- **DRaFT test** (`results/test_draft_neg15`): 2 candidates, target -1.5 → **0% sign match** (predictions 1.33, 2.29 eV/atom).

---

## Just Implemented

**Timestep-based property loss (V7 fix)**  
Property loss is now computed only when **t < property_loss_max_t** (default 200).  
- **Why**: The predictor was trained on clean structures; at high t, `x0_pred` is very noisy, so its predictions were unreliable and gradients were unhelpful.  
- **Effect**: Property loss is applied only on ~20% of steps (low noise), where the predictor is more accurate.  
- **Config**: `configs/diffusion_config.yaml` → `property_loss_max_t: 200`.

---

## Recommended Next Steps

### 1. Retrain diffusion model (V7) – **do this first**
Train a new run with the timestep threshold so property loss uses cleaner structures:

```bash
python scripts/train_diffusion.py --config configs/diffusion_config.yaml --output-dir results/diffusion_v7_low_t_property_loss
```

- Use a **new output dir** (e.g. `results/diffusion_v7_low_t_property_loss`) so you don’t overwrite V5/V6.  
- Expect **lower** reported property loss than V6 (fewer steps counted) and hopefully better conditioning.

### 2. Test V7 after training
Generate with the best V7 checkpoint and check:

- Sign matching: negative targets → negative predictions.  
- MAE/RMSE vs target formation energy.  
- Compare to V5/V6 in the same setting (same targets, same num samples).

### 3. DRaFT-style fine-tuning (recommended next)
Backprop property reward through the last K denoising steps so the model directly learns to generate structures that match the target (see `docs/RESEARCH_BETTER_TRAINING_STRATEGIES.md`).

```bash
# After you have a diffusion checkpoint (e.g. V7 or V8)
python scripts/finetune_diffusion_draft.py --diffusion-checkpoint results/diffusion_v8_robust_predictor/best_checkpoint.pt --output-dir results/diffusion_draft --K 40 --epochs 20 --batch-size 8
```

Then test with the DRaFT checkpoint:
```bash
python scripts/generate_candidates.py --predictor-checkpoint results/predictor/best_checkpoint.pt --diffusion-checkpoint results/diffusion_draft/best_checkpoint.pt --target-value -1.5 --num-candidates 10 --output-dir results/test_draft_neg15
```

### 4. V8 strategy (implemented): Robust predictor + property loss at all t
- **Step 1 – Fine-tune predictor on noised coordinates:**
  ```bash
  python scripts/finetune_predictor_noisy.py --output-dir results/predictor_robust_noisy --epochs 15
  ```
  Saves `results/predictor_robust_noisy/best_checkpoint.pt`.
- **Step 2 – Train diffusion (V8) with robust predictor (property loss at all timesteps):**
  ```bash
  python scripts/train_diffusion.py --config configs/diffusion_v8_robust_predictor.yaml --output-dir results/diffusion_v8_robust_predictor
  ```
- **Step 3 – Test V8** with target -1.5 and check sign match.

### 5. Optional checks before/during V7
- Run `check_v6_training.py`-style script for V7: confirm `property_loss_count` is below total batches (only low-t batches count).  
- Log or plot property loss vs epoch to ensure it decreases.

---

## Summary

| Step | Action |
|------|--------|
| 1 | V7 trained and tested (default guidance) → 0% sign match |
| 2 | V7 strong-guidance and V8 tested → both **0% sign match** (all positive predictions for target -1.5). |
| 3 | DRaFT tested → **0% sign match** (same as V7/V8). |
| 4 | **Next**: Explicit sign/regime conditioning (Research doc §5), or Con-CDVAE-style two-phase training, or lower property dropout (0.10–0.15). |

**Quick re-run (strong guidance):**
```bash
python scripts/generate_candidates.py --predictor-checkpoint results/predictor/best_checkpoint.pt --diffusion-checkpoint results/diffusion_v7_low_t_property_loss/best_checkpoint.pt --target-value -1.5 --num-candidates 10 --output-dir results/test_v7_strong_guidance --guidance-scale 35 --max-refinement-steps 35
```
