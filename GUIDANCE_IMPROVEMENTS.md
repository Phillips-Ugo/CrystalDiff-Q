# Classifier-Free Guidance Implementation

## What Was Added

### 1. Classifier-Free Guidance in Diffusion Sampling
- **Location**: `models/diffusion/diffusion_model.py` - `p_sample()` method
- **Mechanism**: 
  - Predicts noise with property condition (conditional)
  - Predicts noise without property condition (unconditional)
  - Combines: `guided = uncond + scale * (cond - uncond)`
- **Benefits**: Stronger property conditioning without retraining

### 2. Guidance Scale Parameter
- **Default**: 2.0 (can be adjusted)
- **Effect**: Higher values = stronger property conditioning
- **Range**: 1.0 (no guidance) to 5.0+ (very strong guidance)

### 3. NaN Protection in Guidance
- Checks for NaN/Inf in both conditional and unconditional predictions
- Uses unconditional as fallback if conditional has NaN
- Uses zeros as fallback if both have issues

## How It Works

1. **Conditional Prediction**: Model predicts noise with property condition
2. **Unconditional Prediction**: Model predicts noise without property condition  
3. **Guidance**: Amplifies the difference between conditional and unconditional
4. **Result**: Stronger steering toward target property value

## Model Integrity

- ✅ No model weights modified
- ✅ No training data modified
- ✅ Backward compatible (guidance_scale=1.0 = original behavior)
- ✅ Safe NaN handling throughout

## Usage

The guidance scale is automatically applied during generation. To adjust:

```python
generator.generate_with_guidance(
    ...,
    guidance_scale=3.0  # Stronger guidance
)
```

## Expected Improvements

- Better alignment with target property values
- Reduced error between predicted and target properties
- More stable generation (NaN protection)
