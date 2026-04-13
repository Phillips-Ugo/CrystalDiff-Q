# Next Steps Plan

## Current Status

✅ **Training Complete**: V5 model with property prediction loss
- **Best Checkpoint**: Epoch 57, Val Loss: 0.723339
- **Location**: `results/diffusion_v5_property_loss/best_checkpoint.pt`
- **Key Improvement**: Property prediction loss added to training objective

## Next Steps

### 1. Test V5 Best Checkpoint ⭐ (IMMEDIATE)
**Goal**: Evaluate if property prediction loss improved property conditioning

**Actions**:
- Generate structures with V5 best checkpoint
- Test multiple target properties (negative and positive formation energies)
- Evaluate property accuracy and sign matching
- Compare with previous model results

**Expected Outcomes**:
- Better property accuracy than previous models
- Correct sign matching (negative targets → negative predictions)
- Improved success rates

### 2. Comprehensive Evaluation
**Goal**: Detailed analysis of generation quality

**Actions**:
- Run evaluation script on generated structures
- Compute metrics: MAE, RMSE, R², success rates
- Generate visualizations
- Compare with training data distribution

### 3. Comparison Analysis
**Goal**: Quantify improvements over previous models

**Actions**:
- Compare V5 results with:
  - V3 (original architecture)
  - V4 (fixed architecture, no LayerNorm)
  - V5 (property prediction loss)
- Document improvements/changes
- Identify remaining issues

### 4. Decision Point
**Based on results, decide**:
- ✅ **If improved**: Document success, consider deployment
- ⚠️ **If partial improvement**: Adjust hyperparameters (property_loss_weight, learning rate)
- ❌ **If no improvement**: Investigate further (architecture, data, training strategy)

## Testing Plan

### Test Cases
1. **Negative Formation Energy**: -1.5 eV/atom (10 candidates)
2. **Negative Formation Energy**: -2.0 eV/atom (10 candidates)
3. **Positive Formation Energy**: +1.0 eV/atom (10 candidates)
4. **Near Zero**: -0.5 eV/atom (10 candidates)

### Key Metrics to Track
- **Property Accuracy**: MAE, RMSE, R²
- **Sign Matching**: % of negative targets producing negative predictions
- **Success Rates**: % within 0.5, 1.0, 2.0 eV of target
- **Structure Quality**: Valid crystal structures

## Files to Create/Update
- `results/test_v5_property_loss/` - Test output directory
- `V5_TEST_RESULTS.md` - Test results summary
- `MODEL_COMPARISON.md` - Comparison with previous models
