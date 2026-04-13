# Diffusion Model Retraining Notes

## Why Retraining is Necessary

The diffusion model was originally trained with `LayerNorm` in the property projection layer. This caused the property embeddings to lose sign information, resulting in:
- Generated structures showing positive formation energies when targeting negative values
- Property embeddings having mean ~0 for all inputs (no differentiation)

## Fix Applied

**File**: `models/diffusion/e3_network.py`
- **Change**: Removed `nn.LayerNorm(dim)` from `property_projection` Sequential
- **Reason**: LayerNorm was normalizing away the property sign information
- **Impact**: Property embeddings now preserve sign information

## Training Configuration

- **Output Directory**: `results/diffusion_v3`
- **Architecture**: Fixed (no LayerNorm in property_projection)
- **Property Embedding Dim**: 256 (enhanced for stronger conditioning)
- **Property Dropout**: 0.25 (25% for classifier-free guidance)
- **Epochs**: 200
- **Early Stopping**: Patience 20

## Key Improvements in This Training

1. **Property Projection**: No LayerNorm - preserves sign information
2. **Property Embedding**: 256 dimensions for stronger conditioning
3. **Classifier-Free Guidance**: 25% dropout for better unconditional/conditional balance
4. **Multi-Layer Property Injection**: Property signal injected at multiple layers

## Monitoring Training

Use the monitoring script:
```bash
python scripts/monitor_retraining.py --output-dir results/diffusion_v3
```

Or check checkpoints directly:
```bash
python scripts/debug/check_training_progress.py --checkpoint-dir results/diffusion_v3
```

## Expected Improvements

After retraining, we expect:
1. **Property Sign Accuracy**: Generated structures should match target sign (negative targets → negative predictions)
2. **Property Accuracy**: Reduced error between target and predicted properties
3. **Better Conditioning**: Stronger response to property conditions

## Next Steps After Training

1. Evaluate the retrained model:
   ```bash
   python scripts/generate_candidates.py \
     --predictor-checkpoint results/predictor/best_checkpoint.pt \
     --diffusion-checkpoint results/diffusion_v3/best_checkpoint.pt \
     --target-property formation_energy \
     --target-value -1.5 \
     --num-candidates 10 \
     --output-dir results/test_retrained
   ```

2. Compare results:
   ```bash
   python scripts/evaluate_generation.py \
     --metadata results/test_retrained/candidates_metadata.json \
     --output-dir results/evaluation_retrained
   ```

3. Run diagnostics:
   ```bash
   python scripts/debug/diagnose_property_sign_issue.py
   python scripts/debug/analyze_property_embeddings.py
   ```

## Training Status

- **Status**: Training in progress
- **Checkpoint Location**: `results/diffusion_v3/`
- **Best Checkpoint**: `results/diffusion_v3/best_checkpoint.pt` (created when validation improves)

## Notes

- Training may take several hours depending on hardware
- Monitor validation loss - should decrease over time
- Early stopping will save the best model automatically
- The fixed architecture should learn better property conditioning
