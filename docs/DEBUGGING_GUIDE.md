# Debugging Guide for Property Conditioning

## Overview

This guide provides debugging strategies and solutions for common issues with property conditioning in the CrystalDiff-Q system.

## Common Issues and Solutions

### Issue 1: Generated Structures Have Wrong Property Values

**Symptoms:**
- Generated structures consistently have properties far from target
- All structures have similar property values regardless of target

**Debugging Steps:**
1. Run `scripts/debug/diagnose_element_sampling.py` to verify element distributions
2. Run `scripts/debug/diagnose_property_flow.py` to trace property condition through network
3. Check generation logs in `debug_logs/` directory
4. Verify property normalization using `tests/test_property_conditioning.py`

**Solutions:**
- Ensure element distributions are loaded correctly
- Verify property condition is being passed to model
- Check classifier-free guidance scale
- Increase property embedding weight in model architecture

### Issue 2: Element Sampling Returns Wrong Elements

**Symptoms:**
- Elements don't match target property range
- Fallback to random elements

**Debugging Steps:**
1. Check element distributions: `python scripts/debug/diagnose_element_sampling.py`
2. Verify element-property correlation: `python scripts/debug/verify_element_property_correlation.py`
3. Check training data distribution: `python scripts/debug/analyze_training_data.py`

**Solutions:**
- Ensure training data has structures in target property range
- Check distribution loading logic in `scripts/generate_candidates.py`
- Verify fallback logic uses appropriate elements

### Issue 3: Property Condition Not Affecting Output

**Symptoms:**
- Model outputs are identical regardless of property condition
- Property conditioning test fails

**Debugging Steps:**
1. Run `python scripts/debug/diagnose_property_flow.py`
2. Check property embedding in model forward pass
3. Verify classifier-free guidance is working
4. Test with `tests/test_property_conditioning.py`

**Solutions:**
- Increase property embedding weight (currently 3x)
- Verify multi-layer property injection is working
- Check guidance scale is > 1.0
- Ensure property condition isn't being masked out

### Issue 4: Iterative Refinement Not Improving Results

**Symptoms:**
- Property predictions don't improve with refinement steps
- Error increases during refinement

**Debugging Steps:**
1. Check refinement logs in generation trace
2. Verify correction direction is correct
3. Test correction factors

**Solutions:**
- Verify error calculation: `error = abs(predicted - target)`
- Check correction direction: should push toward target
- Adjust correction factors based on error magnitude
- Add early stopping if target is reached

### Issue 5: NaN/Inf Values in Generation

**Symptoms:**
- Generation fails with NaN/Inf errors
- Structures are invalid

**Debugging Steps:**
1. Check property normalization for edge cases
2. Verify coordinate normalization
3. Check gradient guidance for instability

**Solutions:**
- Add NaN/Inf checks at each step
- Clamp values to reasonable ranges
- Reduce gradient guidance weight if causing instability
- Verify property condition values are valid

## Debugging Checklist

Before reporting issues, verify:

- [ ] Training data is loaded correctly
- [ ] Element distributions exist for target property range
- [ ] Property normalization is correct
- [ ] Property condition is passed to model
- [ ] Classifier-free guidance is enabled (guidance_scale > 1.0)
- [ ] Model checkpoint is valid
- [ ] No NaN/Inf values in intermediate steps

## Diagnostic Scripts

1. **Element Sampling**: `scripts/debug/diagnose_element_sampling.py`
2. **Property Flow**: `scripts/debug/diagnose_property_flow.py`
3. **Element Correlation**: `scripts/debug/verify_element_property_correlation.py`
4. **Training Data**: `scripts/debug/analyze_training_data.py`
5. **Checkpoint Validation**: `scripts/debug/validate_checkpoint.py`
6. **Trace Analysis**: `scripts/debug/analyze_generation_trace.py`

## Property Conditioning Flow

```
Target Value
    ↓
Normalize (using scaler_info)
    ↓
Property Condition Tensor
    ↓
Property Embedding (3x weight)
    ↓
Multi-layer Injection
    ↓
Classifier-Free Guidance
    ↓
Diffusion Sampling
    ↓
Iterative Refinement
    ↓
Final Structure
```

## Troubleshooting Tips

1. **Start with diagnostics**: Always run diagnostic scripts first
2. **Check logs**: Generation logs in `debug_logs/` contain detailed information
3. **Verify normalization**: Property normalization must match training-time normalization
4. **Test incrementally**: Test each component (normalization, embedding, guidance) separately
5. **Compare to training data**: Generated properties should be in similar range to training data

## Getting Help

If issues persist:
1. Collect diagnostic outputs
2. Check generation trace logs
3. Verify model checkpoint is valid
4. Review training data distribution
5. Check for recent code changes
