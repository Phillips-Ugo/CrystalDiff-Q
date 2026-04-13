# Why the Diffusion Model Isn't Learning Property Conditioning

## The Core Problem

**Yes, you're correct: the diffusion model is NOT learning property conditioning effectively.**

### Current Training Loss

Looking at `scripts/train_diffusion.py` line 84:
```python
# Compute loss (MSE between predicted and actual noise)
loss = nn.MSELoss()(predicted_noise, noise)
```

**The loss ONLY measures noise prediction accuracy. It does NOT measure property matching.**

### What This Means

1. **The model learns to denoise structures** ✅
   - It can generate valid crystal structures
   - It learns the distribution of structures in the training data

2. **The model does NOT learn to condition on properties** ❌
   - The loss is the same whether property_condition is used or not
   - There's no reward for generating structures with target properties
   - The model has no incentive to use the property condition

### Why This Happens

**Standard diffusion training:**
- Loss = `||predicted_noise - actual_noise||²`
- This teaches the model: "Given noisy structure X at timestep t, predict the noise"
- The model learns: "What noise was added to get from clean structure to noisy structure"

**Property-conditioned diffusion training (what we need):**
- Loss should also include: "Does the generated structure have the target property?"
- Currently missing: Property prediction loss or property-aware weighting

## The Evidence

### Training Process
- ✅ Property condition is passed to the model (line 78-80)
- ✅ Classifier-free guidance is used (25% dropout)
- ❌ Loss doesn't check if property matches target
- ❌ Model has no feedback on property accuracy

### Generation Results
- ❌ 0% sign matching (negative targets → positive predictions)
- ❌ ~3 eV/atom error (very high)
- ❌ Model generates structures but ignores property condition

## The Solution

We need to add a **property prediction loss** to the training:

### Option 1: Add Property Prediction Loss (Recommended)

During training, after predicting noise:
1. Predict the clean structure: `x0_pred = (xt - predicted_noise * sqrt(1-alpha_t)) / sqrt(alpha_t)`
2. Use the predictor model to predict property from `x0_pred`
3. Add loss term: `property_loss = |predicted_property - target_property|`
4. Total loss: `total_loss = noise_loss + λ * property_loss`

This explicitly rewards the model for generating structures with target properties.

### Option 2: Property-Aware Loss Weighting

Weight the noise prediction loss by property error:
- Structures far from target property get higher loss weight
- Structures close to target property get lower loss weight
- This encourages the model to generate structures matching properties

### Option 3: Two-Stage Training

1. **Stage 1**: Train structure generation (current approach)
2. **Stage 2**: Fine-tune with property prediction loss

## Why Current Fixes Didn't Work

We fixed:
- ✅ Normalization (sign preservation)
- ✅ Property weights (5x/1.5x injection)
- ✅ Architecture (removed LayerNorm)
- ✅ Generation parameters (guidance scale, refinement)

**But these are all inference-time fixes. The model weights were learned with the old training loss that doesn't reward property matching.**

## Next Steps

1. **Modify training loss** to include property prediction
2. **Retrain the model** with the new loss
3. **Test generation** to verify property conditioning works

This is the fundamental fix needed to make property-guided generation work.
