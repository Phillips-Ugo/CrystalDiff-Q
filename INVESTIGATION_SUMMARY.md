# Property Conditioning Investigation Summary

## Critical Issues Found

### 1. Normalization Sign Loss ⚠️
- **Problem**: Targets near mean normalize to positive values
- **Example**: -1.0 → 0.2266 (positive!)
- **Impact**: Property condition loses sign information
- **Status**: ✅ Fixed with sign-preserving normalization

### 2. Weak Property Signal
- **Problem**: Property injection weights too low
- **Impact**: Property signal gets diluted through layers
- **Status**: ✅ Fixed by increasing weights (3x→5x, 0.8x→1.5x)

### 3. Model Architecture Mismatch
- **Problem**: Checkpoint trained with old weights/normalization
- **Impact**: Fixes don't help without retraining
- **Status**: ⚠️ Need to retrain with fixes

## Fixes Applied

1. ✅ **Sign-preserving normalization** in `scripts/generate_candidates.py`
2. ✅ **Increased property weights** in `models/diffusion/e3_network.py`
   - Initial: 3.0x → 5.0x
   - Re-injection: 0.8x → 1.5x

## Test Results

After fixes:
- **Sign match**: Still 0% (model needs retraining)
- **Property accuracy**: Similar (~3 eV/atom error)

## Root Cause

The checkpoint was trained with:
- Old normalization (sign loss)
- Old property weights (3x, 0.8x)

Even though we fixed the code, the model weights were learned with the old behavior, so the fixes don't help without retraining.

## Solution

**Retrain the model** with:
1. Fixed normalization (sign-preserving)
2. Increased property weights (5x, 1.5x)
3. Fixed architecture (no LayerNorm)

This will ensure the model learns property conditioning correctly from the start.

## Next Steps

1. ✅ Investigate property conditioning mechanism
2. ✅ Fix normalization and increase weights
3. ⏳ Retrain model with fixes
4. ⏳ Test retrained model
5. ⏳ Evaluate improvements
