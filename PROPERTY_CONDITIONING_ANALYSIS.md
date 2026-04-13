# Property Conditioning Analysis

## Test Results Summary

### Test 1: Target -2.0 eV/atom
- **Generated values**: 0.89 - 2.01 eV/atom (all positive)
- **Average error**: 3.64 eV/atom
- **Issue**: Model generates positive values when targeting negative

### Test 2: Target 0.5 eV/atom  
- **Generated values**: 1.38 - 2.02 eV/atom
- **Average error**: 1.32 eV/atom
- **Issue**: Model consistently generates higher values

### Test 3: Target -1.5 eV/atom (after improvements)
- **Generated values**: 1.00 - 1.95 eV/atom (still all positive)
- **Average error**: 3.15 eV/atom
- **Issue**: Improvements didn't help - still generating positive values

### Test 4: Target 0.0 eV/atom (after improvements)
- **Generated values**: 1.57 - 1.97 eV/atom (still all positive)
- **Average error**: 1.78 eV/atom
- **Issue**: Model consistently generates positive formation energies

## Root Cause Analysis

1. **Property Condition Integration**: The property condition is only added once at the beginning of the forward pass (line 227 in e3_network.py). It gets diluted through 6 layers of processing.

2. **Training Data Distribution**: 
   - Mean: -1.29 eV/atom
   - Range: [-5.15, 4.14] eV/atom
   - The model may have learned a bias toward positive values

3. **Classifier-Free Guidance**: While implemented, the guidance scale (15.0) might not be strong enough, or the model didn't learn to respond to property conditions effectively during training.

4. **Property Embedding**: The property embedding uses a 2-layer MLP with LayerNorm, but it's only added once and may not be strong enough.

## Recommendations

1. **Multi-layer Property Injection**: Inject property condition at multiple layers, not just the first
2. **Stronger Property Embedding**: Use a deeper/more expressive property embedding network
3. **Conditional Batch Normalization**: Use property condition to modulate batch normalization parameters
4. **Cross-Attention to Property**: Use cross-attention between structure features and property condition
5. **Retrain with Higher Guidance**: Retrain with higher classifier-free guidance dropout (25-30%) and stronger property conditioning loss
6. **Property-Aware Sampling**: Adjust sampling strategy to explicitly favor structures with target properties

## Current Status

- ✅ Model generates valid crystal structures
- ✅ Classifier-free guidance is implemented
- ✅ Iterative refinement is implemented
- ❌ Property conditioning is not effective (all structures have positive formation energies)
- ❌ Generated properties are far from target values
