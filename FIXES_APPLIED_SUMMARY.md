# Property Conditioning Fixes Applied

## Issues Identified

1. **Normalization Sign Loss**: Targets near mean (-1.298) normalize to positive values
   - Example: -1.0 → 0.2266 (positive!)
   - Causes property condition to lose sign information

2. **Weak Property Signal**: Property injection weights were too low
   - Initial: 3.0x
   - Re-injection: 0.8x

## Fixes Applied

### 1. Sign-Preserving Normalization ✅
**File**: `scripts/generate_candidates.py`

**Changes**:
- Added sign preservation logic in `normalize_property`
- Detects when sign is lost (negative target → positive normalized)
- Applies correction to ensure negative targets stay negative
- Uses shift and sign correction to preserve sign

**Code**:
```python
# If original value is negative but normalized is positive (sign loss),
# apply sign correction to ensure negative targets stay negative
if original_sign < 0 and normalized > 0:
    normalized = normalized - 0.5  # Shift to make it negative
    if normalized > 0:  # Still positive, use stronger correction
        normalized = -abs(normalized) - 0.3  # Force negative

# Final sign check: ensure sign is preserved
normalized_sign = np.sign(normalized)
if original_sign != 0 and normalized_sign != 0 and original_sign != normalized_sign:
    normalized = original_sign * abs(normalized) - 0.2 * original_sign
```

### 2. Increased Property Injection Weights ✅
**File**: `models/diffusion/e3_network.py`

**Changes**:
- Initial injection: 3.0x → **5.0x** (67% increase)
- Re-injection: 0.8x → **1.5x** (88% increase)
- Total effective signal: 5.4x → **9.5x** (76% increase)

**Impact**:
- Much stronger property conditioning signal
- Property information less likely to be diluted through layers
- Better property-guided generation

## Expected Improvements

1. **Sign Matching**: Should improve from 0% to >50%
2. **Property Accuracy**: Should reduce error
3. **Reliability**: More consistent property-guided generation

## Testing

Test with:
```bash
python scripts/generate_candidates.py \
  --predictor-checkpoint results/predictor/best_checkpoint.pt \
  --diffusion-checkpoint results/diffusion_v3_fixed/best_checkpoint.pt \
  --target-property formation_energy \
  --target-value -1.5 \
  --num-candidates 10 \
  --output-dir results/test_fixed_normalization \
  --device cpu
```

## Next Steps

1. ✅ Test fixes
2. ⏳ Evaluate results
3. ⏳ Further optimize if needed
4. ⏳ Consider retraining with new weights (optional)
