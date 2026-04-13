# Negative Formation Energy Target (e.g. -1.5 eV/atom)

## Status

For **target formation energy -1.5**, generation currently yields **0% sign match**: the predictor assigns **positive** FE to all generated structures. For **target +0.5**, sign match is 100%. Metrics and storage use **raw** space consistently (see property-conditioning fixes below).

## What Was Implemented

1. **Data & units**
   - `scripts/audit_formation_energy_data.py`: reports scaler and training FE distribution (~86% negative in train set).
   - Predictor output is **normalized**; generation converts to **raw** via `inverse_transform_property` for comparison and metadata. Diffusion conditioning uses **training-consistent** normalization `(x - mean) / std` only (no sign hacks).

2. **Diffusion sampling**
   - Gradient guidance uses **normalized** target (`target_value_normalized`) so the gradient matches the predictor space.
   - **Fixed** coordinate scaling for the predictor: `(xt + 5) / 10` every step (no per-step min/max).
   - Stronger gradient for negative targets: `base_scale=0.05`, more steps (last 50%), `predictor_guidance_weight=10`.

3. **Conditioning**
   - E3 diffusion: FiLM layers for property conditioning; optional `property_embed_dim` in config.
   - Diffusion training: load checkpoint with `strict=False` when adding FiLM; `--reset-patience` or reset flag when resuming after architecture change.

4. **Predictor**
   - `PropertyLoss`: optional **sign_loss_weight** (config `sign_loss_weight: 0.5`) to penalize sign mismatch.

5. **DRaFT**
   - Reward in **normalized** space: `-|pred_norm - target_norm|`.
   - **Sign-match bonus**: `reward += sign_bonus_weight * mean(sign_match)`. Use `--sign-bonus 1.0` (default) or `2.0` for stronger push.

## Recommended Commands for Negative Targets

**DRaFT (stronger sign bonus, more epochs):**
```bash
python scripts/finetune_diffusion_draft.py \
  --diffusion-checkpoint results/diffusion_rerun/best_checkpoint.pt \
  --predictor-checkpoint results/predictor/best_checkpoint.pt \
  --data-dir data/processed --output-dir results/diffusion_draft \
  --epochs 30 --sign-bonus 2.0
```

**Generation (higher guidance, more refinement):**
```bash
python scripts/generate_candidates.py \
  --predictor-checkpoint results/predictor/best_checkpoint.pt \
  --diffusion-checkpoint results/diffusion_draft/best_checkpoint.pt \
  --target-property formation_energy --target-value -1.5 \
  --num-candidates 10 --output-dir results/eval_draft \
  --guidance-scale 40 --max-refinement-steps 40
python scripts/evaluate_candidates.py results/eval_draft --property formation_energy
```

## Likely Bottleneck

**Predictor bias on OOD structures**: the predictor was trained on real crystals; diffusion outputs can be out-of-distribution. The predictor may regress toward positive FE for such inputs. DRaFT trains on noised **real** data, so reward improvement there does not guarantee negative FE when generating from **noise** with a fixed negative target.

## Next Steps (if pursuing negative-FE generation)

- Retrain predictor with stronger **sign_loss_weight** and/or oversample negative-FE examples.
- Try **higher** `--sign-bonus` (e.g. 2.0–3.0) and more DRaFT epochs.
- Consider **direct coordinate optimization** (minimize `(pred - target)^2` over coords) to test whether the predictor can output negative FE for any structure in your representation.
