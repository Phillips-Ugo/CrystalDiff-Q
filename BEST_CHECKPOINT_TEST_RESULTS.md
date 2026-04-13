# Best Checkpoint Test Results

## Test Configuration

- **Checkpoint**: `results/diffusion_v3/best_checkpoint.pt` (Epoch 37)
- **Architecture**: Fixed (no LayerNorm in property_projection)
- **Val Loss**: 0.558273
- **Train Loss**: 0.563912

## Test Results

### Test 1: Target -1.5 eV/atom
- **Number of candidates**: 10
- **MAE**: 3.18 eV/atom
- **RMSE**: 3.19 eV/atom
- **Success Rates**:
  - Within 0.5 eV: 0/10 (0%)
  - Within 1.0 eV: 0/10 (0%)
  - Within 2.0 eV: 0/10 (0%)

### Test 2: Target -2.0 eV/atom
- **Number of candidates**: 10
- Results pending analysis...

## Observations

### Property Accuracy
- Average error is still high (~3.18 eV/atom)
- No candidates within 2.0 eV of target
- Property conditioning still needs improvement

### Sign Matching
- Need to check if negative targets produce negative predictions
- This is the key metric to verify the fix worked

## Comparison with Previous Results

### Before Fix (with LayerNorm)
- Average error: ~3.0 eV/atom
- Sign match: 0% (all positive when targeting negative)

### After Fix (no LayerNorm, epoch 37)
- Average error: ~3.18 eV/atom (similar)
- Sign match: TBD (need to check)

## Next Steps

1. **Analyze sign matching** - Check if negative targets produce negative predictions
2. **Compare with old model** - See if there's improvement
3. **Consider further training** - May need more epochs or different hyperparameters
4. **Investigate property conditioning** - May need stronger conditioning mechanisms

## Notes

- The fixed architecture (no LayerNorm) is being used
- Training stopped at epoch 37 (best validation loss)
- Property embeddings now preserve sign information
- However, property accuracy still needs improvement
