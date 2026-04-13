# Training Improvements Implemented (Research-Backed)

Summary of changes implemented from web/literature research to improve property-conditioned crystal diffusion training (formation energy sign matching).

## 1. Explicit Sign / Regime Conditioning (Con-CDVAE-style)

**Source:** Con-CDVAE (arXiv:2403.12478), discrete + continuous conditioning; our RESEARCH_BETTER_TRAINING_STRATEGIES.md §5.

**What:** The model now receives **two** property inputs instead of one:
- `[normalized_formation_energy, is_negative]`
- `is_negative = 1.0` if target < 0, else `0.0`

This gives the network an explicit discrete signal for “negative vs positive” instead of relying only on a normalized scalar.

**Config:** `configs/diffusion_config.yaml`
- `use_sign_condition: true`
- `model.property_dim: 2`

**Code:** Training and validation build `(batch, 2)` when `use_sign_condition` is true. Generation (`generate_candidates.py`) and DRaFT (`finetune_diffusion_draft.py`) pass `property_dim` and build `(batch, 2)` for sign-conditioned checkpoints.

---

## 2. Two-Phase Training (Con-CDVAE-style)

**Source:** Con-CDVAE two-step training; phase 1 = learn structure, phase 2 = learn property.

**What:**
- **Phase 1** (epochs `0 .. phase_1_epochs - 1`): High property dropout (`phase_1_property_dropout`, default 0.5), optional zero property loss (`phase_1_property_loss_weight: 0`). Model learns the structure distribution first.
- **Phase 2** (epochs `phase_1_epochs .. end`): Low property dropout (`phase_2_property_dropout`, default 0.1), full property loss. Model learns to align with the target property.

**Config:** `configs/diffusion_config.yaml`
- `phase_1_epochs: null`  → two-phase **off** (single phase with `property_dropout`).
- Set `phase_1_epochs: 80` (e.g.) to enable two-phase.
- `phase_1_property_dropout: 0.5`, `phase_2_property_dropout: 0.1`, `phase_1_property_loss_weight: 0.0`.

**Code:** `scripts/train_diffusion.py` chooses dropout and property-loss weight per epoch from the current phase.

---

## 3. Configurable Property Dropout

**Source:** Classifier-free guidance (Ho & Salimans); FreeGress; “lower dropout (0.10–0.15)” for stronger conditioning.

**What:** Single-phase training uses `property_dropout` (default 0.25). When two-phase is enabled, phase 2 uses `phase_2_property_dropout: 0.1` so the model sees the condition more often.

**Config:** `training.property_dropout`, `training.phase_1_property_dropout`, `training.phase_2_property_dropout`.

---

## How to Run

**Train with sign conditioning + optional two-phase:**
```bash
# Default: sign conditioning, single-phase (property_dropout=0.25)
python scripts/train_diffusion.py --config configs/diffusion_config.yaml --output-dir results/diffusion_v9_sign_conditioning

# With two-phase: edit config to set phase_1_epochs: 80, then:
python scripts/train_diffusion.py --config configs/diffusion_config.yaml --output-dir results/diffusion_v9_two_phase
```

**Generate (model expects property_dim=2):**
```bash
python scripts/generate_candidates.py \
  --predictor-checkpoint results/predictor/best_checkpoint.pt \
  --diffusion-checkpoint results/diffusion_v9_sign_conditioning/best_checkpoint.pt \
  --target-value -1.5 --num-candidates 10 --output-dir results/test_v9_neg15
```

**Backward compatibility:** Checkpoints trained with `property_dim: 1` still work; generation uses `property_dim` from the checkpoint config and builds `(batch, 1)` or `(batch, 2)` accordingly.
