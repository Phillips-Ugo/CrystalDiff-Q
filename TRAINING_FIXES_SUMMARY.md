# Training Fixes Summary - Property Prediction Loss

## Problem Identified

The diffusion model was **not learning property conditioning** because:
- Training loss only measured noise prediction: `loss = MSE(predicted_noise, actual_noise)`
- **No loss term for property matching**
- Model had no incentive to generate structures with target properties

## Solution Implemented

### 1. Added Property Prediction Loss

**Modified**: `scripts/train_diffusion.py`

- After predicting noise, compute predicted clean structure `x0_pred` from `predicted_noise`
- Use predictor model to predict property from `x0_pred`
- Add property loss: `property_loss = MSE(predicted_property, target_property)`
- Total loss: `loss = noise_loss + λ * property_loss`

### 2. Load Predictor Model During Training

**Added**:
- Load predictor checkpoint from `results/predictor/best_checkpoint.pt`
- Freeze predictor parameters (only use for loss computation)
- Use predictor to compute property loss during training

### 3. Configuration Updates

**Modified**: `configs/diffusion_config.yaml`

- Added `property_loss_weight: 0.1` (configurable weight for property loss)

## Code Changes

### Training Loop (`train_epoch`)

```python
# Compute noise prediction loss
noise_loss = nn.MSELoss()(predicted_noise, noise)

# Add property prediction loss
if predictor_model is not None and use_condition:
    # Compute x0_pred from predicted noise
    x0_pred = (noisy_coords - sqrt_one_minus * predicted_noise) / sqrt_alphas
    
    # Predict property from x0_pred
    property_predictions = predictor_model(atomic_types, x0_pred, mask, lattice_params)
    
    # Property loss
    property_loss = nn.MSELoss()(predicted_property, target_property)

# Total loss
loss = noise_loss + property_loss_weight * property_loss
```

### Predictor Loading

```python
# Load predictor model
predictor_model = TransformerPredictor(**predictor_config["model"]).to(device)
predictor_model.load_state_dict(predictor_checkpoint["model_state_dict"])
predictor_model.train()  # Allow gradients
# Freeze parameters (only use for loss, don't update)
for param in predictor_model.parameters():
    param.requires_grad = False
```

## Expected Improvements

1. **Property Conditioning**: Model will learn to generate structures matching target properties
2. **Sign Matching**: Should improve from 0% to higher percentage
3. **Property Accuracy**: Should reduce error from ~3 eV/atom to lower values

## Training Status

- **Output Directory**: `results/diffusion_v5_property_loss`
- **Status**: Training in progress
- **Property Loss Weight**: 0.1 (10% of total loss)

## Next Steps

1. Monitor training progress
2. Test trained model on property-guided generation
3. Evaluate property accuracy and sign matching
4. Adjust `property_loss_weight` if needed (currently 0.1)

## Key Insight

**The fundamental issue was the training objective.** The model was learning to denoise structures but had no incentive to match target properties. By adding property prediction loss, we explicitly reward the model for generating structures with desired properties.
