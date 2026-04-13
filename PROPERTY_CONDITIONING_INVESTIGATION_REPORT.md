# Property Conditioning Investigation Report

## Critical Issues Found

### 1. Normalization Sign Loss ⚠️ CRITICAL

**Problem**: Targets near the mean lose their sign during normalization
- Target -1.0 → Normalized 0.2266 (positive!)
- Target -1.5 → Normalized -0.1532 (OK)
- Target -2.0 → Normalized -0.5329 (OK)

**Root Cause**: 
- Mean: -1.298, Std: 1.317
- Standardization: (x - mean) / std
- Targets between -1.298 and 0 normalize to positive values
- This causes sign loss for moderately negative targets

**Impact**: 
- Property condition loses sign information
- Model receives positive condition for negative targets
- Results in positive predictions for negative targets

### 2. Property Signal Strength

**Status**: Property condition DOES affect output
- Difference between -2.0 and +2.0: ~0.11
- Classifier-free guidance working correctly
- Guided noise shows proper sign differentiation:
  - -2.0 → -0.576 (negative) ✓
  - -1.0 → -0.295 (negative) ✓
  - 0.0 → -0.200 (negative)
  - 1.0 → 0.041 (positive) ✓
  - 2.0 → 0.449 (positive) ✓

**Observation**: Signal is present but may need strengthening

### 3. Property Injection Weights

**Current Configuration**:
- Initial injection: 3.0x property embedding
- Re-injection (every other layer): 0.8x
- Total effective: 5.4x

**Status**: Reasonable, but could be increased

## Recommendations

### Priority 1: Fix Normalization Sign Loss

**Option A**: Use sign-preserving normalization
- Preserve sign explicitly: `sign(x) * normalize(abs(x))`
- Or use shifted normalization to ensure negative targets stay negative

**Option B**: Adjust normalization range
- Use min-max normalization instead of standardization
- Or shift the normalization to preserve sign

**Option C**: Post-normalization sign correction
- After normalization, check if sign was lost
- If target < 0 but normalized > 0, apply correction

### Priority 2: Strengthen Property Conditioning

1. **Increase property injection weights**:
   - Initial: 3.0x → 5.0x
   - Re-injection: 0.8x → 1.5x

2. **Increase guidance scale**:
   - Current: 15.0
   - Try: 20.0-30.0

3. **More frequent re-injection**:
   - Current: Every other layer
   - Try: Every layer

### Priority 3: Improve Iterative Refinement

1. **More aggressive correction**:
   - Current correction factors may be too conservative
   - Increase correction strength for large errors

2. **Better normalization in refinement**:
   - Use corrected normalization during refinement
   - Ensure sign is preserved

## Next Steps

1. ✅ **Fix normalization** - Implement sign-preserving normalization
2. ✅ **Increase property weights** - Strengthen property signal
3. ✅ **Test improvements** - Verify sign matching works
4. ✅ **Evaluate results** - Check property accuracy

## Files to Modify

1. `scripts/generate_candidates.py`:
   - Fix `normalize_property` to preserve sign
   - Increase property injection weights (if possible)
   - Improve iterative refinement

2. `models/diffusion/e3_network.py`:
   - Increase property injection weights
   - More frequent re-injection

3. `models/diffusion/diffusion_model.py`:
   - Increase default guidance scale
   - Improve classifier-free guidance

## Expected Improvements

After fixes:
- **Sign matching**: Should improve from 0% to >50%
- **Property accuracy**: Should reduce error from ~3 eV/atom
- **Reliability**: More consistent property-guided generation
