# V6 Training Changes - Increased Property Loss Weight

## Problem Identified

After analyzing the training data, we found:
- **Training data has 86.3% negative formation energies** ✅
- **V5 model with property_loss_weight=0.1 still generates 100% positive values** ❌
- **Conclusion**: The problem is NOT the data, but the model learning

## Root Cause Analysis

The property loss weight of 0.1 means:
- Property matching is only **10% as important** as noise prediction
- The model prioritizes learning noise distribution over property matching
- Property loss gradients are overwhelmed by noise loss gradients

## Solution Implemented

### 1. Increased Property Loss Weight
- **Before**: `property_loss_weight: 0.1`
- **After**: `property_loss_weight: 1.0`
- **Impact**: Property matching is now **as important** as noise prediction

### 2. Enhanced Loss Tracking
Added separate tracking for:
- `noise_loss`: MSE between predicted and actual noise
- `property_loss`: MSE between predicted and target property
- `property_loss_count`: Number of batches where property loss was computed

This allows us to:
- Monitor if property loss is actually decreasing
- Verify that property loss is being computed correctly
- Identify if property loss is being overwhelmed by noise loss

### 3. Improved Training Output
Training now displays:
```
Train Loss: X.XXXXXX (Noise: Y.YYYYYY, Property: Z.ZZZZZZ)
Val Loss: X.XXXXXX (Noise: Y.YYYYYY, Property: Z.ZZZZZZ)
```

## Expected Outcomes

With `property_loss_weight = 1.0`:

1. **Property loss should decrease** during training
2. **Model should learn** to generate structures matching target properties
3. **Sign matching should improve** - negative targets should produce negative predictions
4. **Property accuracy should improve** - lower MAE/RMSE

## Training Configuration

- **Model**: V6 Diffusion Model
- **Property Loss Weight**: 1.0 (10x increase from V5)
- **Output Directory**: `results/diffusion_v6_high_property_loss`
- **Early Stopping**: 20 epochs patience
- **All other hyperparameters**: Same as V5

## Monitoring

Use `check_v6_training.py` to monitor:
- Training progress
- Noise loss vs Property loss
- Whether property loss is decreasing
- Best validation loss

## Next Steps

1. **Monitor training** - Check if property loss decreases
2. **Test best checkpoint** - Evaluate property-guided generation
3. **Compare with V5** - Verify improvement in sign matching and accuracy
4. **If needed**: Further increase property_loss_weight (e.g., 2.0) or try alternative strategies

## Files Modified

1. `configs/diffusion_config.yaml` - Increased property_loss_weight to 1.0
2. `scripts/train_diffusion.py` - Added separate loss tracking
3. `check_v6_training.py` - New monitoring script

## Rationale

Since the training data has excellent coverage of negative formation energies (86.3%), the issue must be with how the model learns. By making property matching as important as noise prediction, we force the model to learn property conditioning more effectively.

This is a **critical change** that should address the root cause of the property conditioning failure.
