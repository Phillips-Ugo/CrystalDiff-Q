# Training Data Distribution Analysis

## Summary

**The training data has a GOOD distribution of negative formation energies!**

## Key Statistics

### Raw Formation Energy Distribution
- **Total samples**: 3,821 structures
- **Mean**: -1.294 eV/atom (negative!)
- **Std**: 1.312 eV/atom
- **Min**: -5.154 eV/atom
- **Max**: 4.142 eV/atom
- **Median**: -1.192 eV/atom

### Sign Distribution
- **Negative (< 0)**: 3,298 structures (86.31%) ✅
- **Zero (= 0)**: 3 structures (0.08%)
- **Positive (> 0)**: 520 structures (13.61%)

### Range Distribution
- **Very Stable (< -2.0)**: 1,386 structures (36.27%)
- **Stable (-2.0 to -1.0)**: 646 structures (16.91%)
- **Moderate (-1.0 to 0)**: 1,266 structures (33.13%)
- **Unstable (0 to 1.0)**: 388 structures (10.15%)
- **Very Unstable (> 1.0)**: 135 structures (3.53%)

### Percentiles
- **5th**: -3.25 eV/atom
- **10th**: -2.97 eV/atom
- **25th**: -2.40 eV/atom
- **50th**: -1.19 eV/atom
- **75th**: -0.31 eV/atom
- **90th**: 0.11 eV/atom
- **95th**: 0.67 eV/atom

## Normalized Formation Energy Distribution

- **Mean**: 0.003 (very close to 0, as expected for standardization)
- **Std**: 0.997 (very close to 1, as expected)
- **Min**: -2.928
- **Max**: 4.132

### Sign Distribution (Normalized)
- **Negative (< 0)**: 1,866 structures (48.84%)
- **Positive (> 0)**: 1,955 structures (51.16%)

**Note**: After normalization, the distribution is roughly balanced (48.84% negative, 51.16% positive), which is expected since the mean is close to zero.

## Scaler Information

- **Type**: Standardization
- **Mean**: -1.298 eV/atom
- **Std**: 1.317 eV/atom

## Key Findings

### ✅ Data Quality is Good
1. **86.31% of structures have negative formation energies** - This is excellent!
2. **Mean is negative (-1.294 eV/atom)** - No bias toward positive values
3. **Good coverage of stable structures** - 53.18% are stable or very stable (< -1.0 eV/atom)
4. **Wide range** - From -5.15 to +4.14 eV/atom

### ⚠️ The Problem is NOT the Data

Since the training data has:
- 86.31% negative formation energies
- Negative mean (-1.294 eV/atom)
- Good distribution across stability ranges

**The issue must be with:**
1. **Model learning**: The model is not learning to condition on negative properties
2. **Property loss weight**: The weight (0.1) may be too small compared to noise loss
3. **Property conditioning mechanism**: The embedding/injection may still be too weak
4. **Normalization during inference**: There may be issues with how negative targets are normalized and passed to the model
5. **Training dynamics**: The property loss may be dominated by noise loss during training

## Implications

### Why Model Generates Only Positive Values

Given that the data has 86.31% negative values, but the model generates 100% positive values, this suggests:

1. **Property loss is too weak**: The property_loss_weight of 0.1 means property matching is only 10% as important as noise prediction. The model prioritizes learning the noise distribution over property matching.

2. **Noise loss dominates**: During training, the noise prediction loss (which doesn't care about properties) is much larger than the property loss, so gradients from property loss are overwhelmed.

3. **Property conditioning signal is weak**: Even with multi-layer injection, the property signal may be getting diluted or ignored by the model.

4. **Inference-time normalization issue**: Despite fixes, there may still be issues with how negative targets are normalized and passed to the model during generation.

## Recommendations

### 1. Increase Property Loss Weight (HIGH PRIORITY)
- Current: 0.1
- Try: 0.5, 1.0, or even 2.0
- This will make property matching more important than noise prediction

### 2. Analyze Training Loss Components
- Check if property loss is actually decreasing during training
- Verify that property loss gradients are not being overwhelmed by noise loss
- Consider using separate optimizers or learning rates for different loss components

### 3. Check Normalization During Inference
- Verify that negative targets are correctly normalized
- Ensure the sign-preserving normalization is working correctly
- Test with different target values to see if there's a threshold effect

### 4. Consider Alternative Training Strategies
- **Two-stage training**: Train on noise first, then fine-tune with high property loss weight
- **Curriculum learning**: Start with easy property targets, gradually increase difficulty
- **Weighted sampling**: Oversample negative examples during training (though data is already good)

### 5. Investigate Model Architecture
- Check if property embeddings are actually being used by the model
- Verify that multi-layer injection is working correctly
- Consider increasing property embedding dimension further

## Conclusion

**The training data is NOT the problem.** The data has excellent coverage of negative formation energies (86.31%). The issue is with how the model learns from this data or how property conditioning is implemented.

The most likely culprit is that the **property loss weight (0.1) is too small**, causing the model to prioritize noise prediction over property matching. Increasing this weight should be the next step.
