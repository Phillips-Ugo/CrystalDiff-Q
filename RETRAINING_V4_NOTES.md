# Retraining V4 - With All Fixes Applied

## Training Started ✅

A fresh retraining has been initiated with **all fixes applied**:

### Fixes Included

1. ✅ **Sign-Preserving Normalization**
   - Fixed in `scripts/generate_candidates.py`
   - Ensures negative targets stay negative after normalization

2. ✅ **Increased Property Weights**
   - Initial injection: 5.0x (was 3.0x)
   - Re-injection: 1.5x (was 0.8x)
   - Fixed in `models/diffusion/e3_network.py`

3. ✅ **Fixed Architecture**
   - No LayerNorm in property_projection
   - Preserves property sign information

### Training Configuration

- **Output Directory**: `results/diffusion_v4_fixed`
- **Architecture**: Fixed (no LayerNorm, increased weights)
- **Property Dropout**: 25%
- **Property Embed Dim**: 256
- **Batch Size**: 16
- **Epochs**: 200
- **Device**: CPU

### Expected Improvements

After training completes, we expect:
1. **Sign Matching**: 0% → >50%
2. **Property Accuracy**: ~3 eV/atom → <2 eV/atom
3. **Reliability**: More consistent property-guided generation

### Monitoring

Check training status:
```bash
python check_v4_training.py
```

Or monitor continuously:
```bash
python scripts/monitor_retraining.py --output-dir results/diffusion_v4_fixed
```

### Timeline

- **Per Epoch**: ~1.7 minutes
- **Total Time**: ~5.6 hours for 200 epochs
- **First Checkpoint**: Should appear after epoch 1

### Next Steps After Training

1. Test retrained model:
   ```bash
   python scripts/generate_candidates.py \
     --predictor-checkpoint results/predictor/best_checkpoint.pt \
     --diffusion-checkpoint results/diffusion_v4_fixed/best_checkpoint.pt \
     --target-property formation_energy \
     --target-value -1.5 \
     --num-candidates 10 \
     --output-dir results/test_v4_fixed
   ```

2. Evaluate results:
   ```bash
   python scripts/evaluate_generation.py \
     --metadata results/test_v4_fixed/candidates_metadata.json \
     --output-dir results/evaluation_v4_fixed
   ```

3. Verify sign matching:
   ```bash
   python scripts/debug/diagnose_property_sign_issue.py
   ```

## Notes

- Training is running in the background
- All fixes are applied in code
- Model will learn with correct normalization and weights
- Early stopping will save best model automatically
