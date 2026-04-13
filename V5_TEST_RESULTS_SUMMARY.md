# V5 Model Test Results Summary

## Test Configuration

- **Model**: V5 Diffusion Model with Property Prediction Loss
- **Checkpoint**: `results/diffusion_v5_property_loss/best_checkpoint.pt` (Epoch 57)
- **Val Loss**: 0.723339
- **Key Feature**: Property prediction loss added to training objective (weight: 0.1)

## Test Results

### Test 1: Target -1.5 eV/atom
- **Number of candidates**: 10
- **Predictions**: All positive (1.23 - 1.95 eV/atom)
- **Mean prediction**: 1.691 eV/atom
- **MAE**: 3.191 eV/atom
- **RMSE**: 3.197 eV/atom
- **Sign match**: 0/10 (0.0%)
- **Success rates**: 0% within 0.5, 1.0, or 2.0 eV

### Test 2: Target -2.0 eV/atom
- **Number of candidates**: 10
- **Predictions**: All positive (1.13 - 1.75 eV/atom)
- **Mean prediction**: 1.476 eV/atom
- **MAE**: 3.476 eV/atom
- **RMSE**: 3.480 eV/atom
- **Sign match**: 0/10 (0.0%)
- **Success rates**: 0% within 0.5, 1.0, or 2.0 eV

## Key Findings

### Critical Issue
- **All predictions are positive** despite negative targets
- **Sign match rate: 0.0%** (0/20 negative targets produced negative predictions)
- **Property prediction loss did NOT fix the sign issue**

### Performance Comparison

| Model | MAE (eV/atom) | Sign Match | Notes |
|-------|---------------|------------|-------|
| V3 (original) | ~3.0 | 0% | Baseline |
| V4 (fixed arch) | ~3.18 | TBD | Fixed LayerNorm issue |
| **V5 (property loss)** | **3.33** | **0%** | Added property prediction loss |

### Analysis

1. **Property prediction loss did not help**: Despite adding explicit property matching to the training objective, the model still cannot generate structures with negative formation energies.

2. **Consistent positive bias**: All generated structures have positive formation energies (1.1-1.9 eV/atom), regardless of target value.

3. **No improvement over previous models**: Error rates are similar to or worse than previous versions.

## Possible Root Causes

1. **Insufficient property loss weight**: The weight (0.1) may be too small compared to noise loss.

2. **Training data imbalance**: The model may have learned to generate only positive formation energies if the training data is biased.

3. **Property prediction during training**: The property predictor may not be accurate enough on noisy/intermediate structures during training.

4. **Architecture limitations**: The property conditioning mechanism may still be too weak, even with multi-layer injection.

5. **Normalization issues**: Despite fixes, there may still be issues with how negative properties are normalized and passed to the model.

## Recommendations

### Immediate Actions

1. **Increase property loss weight**: Try 0.5, 1.0, or even higher to make property matching more important than noise prediction.

2. **Check training data distribution**: Analyze if training data has sufficient negative formation energy examples.

3. **Verify property predictor accuracy**: Ensure the predictor model is accurate on the types of structures generated during training.

4. **Investigate normalization**: Double-check that negative property values are correctly normalized and passed to the model.

### Alternative Approaches

1. **Separate training stages**: 
   - Stage 1: Train on noise prediction
   - Stage 2: Fine-tune with high property loss weight

2. **Different loss formulation**: 
   - Use asymmetric loss that penalizes sign mismatches more heavily
   - Add explicit sign matching loss term

3. **Architecture changes**:
   - Increase property embedding dimension further
   - Add property-aware attention mechanisms
   - Use property as a direct constraint in generation

4. **Data augmentation**: 
   - Oversample negative formation energy examples
   - Use synthetic data with known negative properties

## Next Steps

1. **Increase property_loss_weight** to 0.5 or 1.0 and retrain
2. **Analyze training data** distribution for formation energies
3. **Test property predictor** on generated structures during training
4. **Consider alternative training strategies** (e.g., curriculum learning, separate stages)

## Conclusion

The V5 model with property prediction loss shows **no improvement** in property conditioning. The fundamental issue of generating only positive formation energies persists. This suggests that either:
- The property loss weight is too small
- There's a deeper architectural or data issue
- The training strategy needs fundamental changes

Further investigation and experimentation are needed to resolve this issue.
