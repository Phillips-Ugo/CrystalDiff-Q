# V6 Test Results Summary

## Training Status

- **Model**: V6 Diffusion Model (property_loss_weight = 1.0)
- **Best Checkpoint**: Epoch 30
- **Best Val Loss**: 1.987
- **Training Status**: Epoch 50/200 (25% complete, patience counter 19/20)

## Loss Components (Epoch 50)

### Training
- **Total Loss**: 1.660
- **Noise Loss**: 0.642 ✅ (Low - model learned noise prediction well)
- **Property Loss**: 1.321 ⚠️ (High - property matching is difficult)
- **Property Loss Batches**: 184/184 (100%)

### Validation
- **Total Loss**: 2.046
- **Noise Loss**: 0.021 ✅ (Very low!)
- **Property Loss**: 1.369 ⚠️ (High - even higher than training)
- **Property Loss Batches**: 30/30 (100%)

## Test Results: Target -1.5 eV/atom

- **All predictions**: Positive (1.05 - 2.01 eV/atom)
- **Mean prediction**: 1.729 eV/atom
- **MAE**: 3.229 eV/atom
- **RMSE**: 3.243 eV/atom
- **Sign match**: 0/10 (0.0%) ❌

## Comparison with V5

| Metric | V5 (weight=0.1) | V6 (weight=1.0) | Change |
|--------|-----------------|-----------------|--------|
| Mean Prediction | 1.691 eV/atom | 1.729 eV/atom | +0.038 (worse) |
| Sign Match | 0/10 (0%) | 0/10 (0%) | No change ❌ |
| MAE | 3.191 eV/atom | 3.229 eV/atom | +0.038 (worse) |
| Property Loss | Not tracked | 1.32-1.37 | High ⚠️ |

## Key Findings

### ❌ No Improvement
1. **Sign match still 0%** - All predictions still positive
2. **MAE slightly worse** - 3.229 vs 3.191 eV/atom
3. **Property loss is HIGH** - 1.32-1.37 suggests property matching is very difficult

### Root Cause Analysis

The high property loss (1.32-1.37) suggests:

1. **Property Predictor Issue**: The property predictor may not be accurate on noisy/intermediate structures (`x0_pred`) during training
   - `x0_pred` is computed from noisy coordinates and predicted noise
   - These intermediate structures may be far from realistic crystal structures
   - The predictor was trained on clean structures, not noisy ones

2. **Training Strategy Issue**: Computing property loss from intermediate structures may not be effective
   - The model learns to denoise, but property prediction from noisy structures is unreliable
   - Property loss gradients may be misleading or too noisy

3. **Architecture Limitation**: Property conditioning mechanism may still be insufficient
   - Even with property_loss_weight=1.0, the model cannot learn property matching
   - May need different approach to property conditioning

## Recommendations

### Option 1: Fix Property Loss Computation (HIGH PRIORITY)
Instead of predicting properties from `x0_pred` (intermediate noisy structure), try:
- **Use actual clean structures**: Only compute property loss when t=0 (or very small t)
- **Use denoised structures**: Apply multiple denoising steps before property prediction
- **Separate property predictor**: Train a predictor specifically for noisy/intermediate structures

### Option 2: Alternative Training Strategy
- **Two-stage training**: 
  - Stage 1: Train on noise prediction only (no property loss)
  - Stage 2: Fine-tune with property loss on clean structures only
- **Curriculum learning**: Start with easy property targets, gradually increase difficulty
- **Weighted sampling**: Focus training on structures with target property ranges

### Option 3: Different Loss Formulation
- **Asymmetric loss**: Heavily penalize sign mismatches
- **Property-aware noise prediction**: Modify noise prediction to be property-aware
- **Direct property constraint**: Use property as a hard constraint during generation

### Option 4: Architecture Changes
- **Stronger property conditioning**: Increase property embedding dimension further
- **Property-aware attention**: Modify attention mechanisms to focus on property-relevant features
- **Separate property head**: Add a dedicated property prediction head to the diffusion model

## Conclusion

**Increasing property_loss_weight to 1.0 did NOT fix the sign issue.**

The fundamental problem appears to be that:
1. Property loss is computed from noisy/intermediate structures (`x0_pred`)
2. The property predictor is not accurate on these structures
3. This leads to high property loss (1.32-1.37) and unreliable gradients

**Next step**: Fix how property loss is computed during training, or use an alternative training strategy that doesn't rely on predicting properties from noisy structures.
