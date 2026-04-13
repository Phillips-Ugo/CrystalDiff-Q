"""Analyze if property conditioning is actually being learned during training."""
import sys
from pathlib import Path
import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

def analyze_training_conditioning():
    """Analyze property conditioning during training."""
    print("=" * 70)
    print("TRAINING PROPERTY CONDITIONING ANALYSIS")
    print("=" * 70)
    
    # Load training data to see property distribution
    formation_energies = None
    train_path = Path("data/processed/train_features.pt")
    if train_path.exists():
        data = torch.load(train_path, map_location='cpu')
        
        if 'targets' in data:
            if 'formation_energy' in data['targets']:
                formation_energies = data['targets']['formation_energy'].numpy()
            elif 'formation_energy_normalized' in data['targets']:
                formation_energies = data['targets']['formation_energy_normalized'].numpy()
    
    if formation_energies is None:
        print("Could not find formation energy in training data")
        print("Skipping training data analysis...")
    else:
        
        print("\n1. TRAINING DATA PROPERTY DISTRIBUTION")
        print("-" * 70)
        print(f"Total structures: {len(formation_energies)}")
        print(f"Formation energy range: [{formation_energies.min():.2f}, {formation_energies.max():.2f}]")
        print(f"Mean: {formation_energies.mean():.2f}")
        print(f"Std: {formation_energies.std():.2f}")
        print(f"Negative: {np.sum(formation_energies < 0)} ({np.sum(formation_energies < 0)/len(formation_energies)*100:.1f}%)")
        print(f"Positive: {np.sum(formation_energies > 0)} ({np.sum(formation_energies > 0)/len(formation_energies)*100:.1f}%)")
        
        # Check property range distribution
        ranges = {
            "very_stable": (-5.0, -2.0),
            "stable": (-2.0, -0.5),
            "moderate": (-0.5, 0.5),
            "unstable": (0.5, 2.0),
            "very_unstable": (2.0, 5.0)
        }
        
        print("\nProperty range distribution:")
        for name, (min_val, max_val) in ranges.items():
            count = np.sum((formation_energies >= min_val) & (formation_energies < max_val))
            print(f"  {name}: {count} ({count/len(formation_energies)*100:.1f}%)")
    
    print("\n" + "=" * 70)
    print("2. TRAINING PROCESS ANALYSIS")
    print("-" * 70)
    
    # Check training script
    train_script = Path("scripts/train_diffusion.py")
    with open(train_script, 'r') as f:
        code = f.read()
    
    print("\nTraining script analysis:")
    
    # Check property dropout
    if 'property_dropout_prob = 0.25' in code:
        print("  [OK] Property dropout: 25% (for classifier-free guidance)")
    else:
        print("  [WARNING] Property dropout may not be 25%")
    
    # Check if property condition is used
    if 'property_condition' in code and 'use_property_condition' in code:
        print("  [OK] Property condition is used in training")
    else:
        print("  [WARNING] Property condition may not be used")
    
    # Check loss computation
    if 'MSELoss' in code and 'predicted_noise' in code:
        print("  [OK] Loss computed on noise prediction (standard)")
    else:
        print("  [WARNING] Loss computation may be incorrect")
    
    print("\n" + "=" * 70)
    print("3. POTENTIAL ISSUES")
    print("-" * 70)
    
    print("\nPossible reasons diffusion model isn't learning property conditioning:")
    print("\n1. PROPERTY DROPOUT TOO HIGH:")
    print("   - Current: 25% dropout (property condition dropped 25% of time)")
    print("   - Issue: Model may learn to ignore property condition")
    print("   - Solution: Reduce dropout or use property-aware loss")
    
    print("\n2. LOSS DOESN'T ENCOURAGE PROPERTY CONDITIONING:")
    print("   - Current: MSE loss on noise prediction only")
    print("   - Issue: Loss doesn't explicitly reward property matching")
    print("   - Solution: Add property prediction loss or property-aware weighting")
    
    print("\n3. PROPERTY SIGNAL TOO WEAK DURING TRAINING:")
    print("   - Current: Property weights may be too low during training")
    print("   - Issue: Model doesn't see strong property signal")
    print("   - Solution: Increase property weights or use stronger conditioning")
    
    print("\n4. TRAINING DATA IMBALANCE:")
    print("   - Current: 86% negative formation energies")
    print("   - Issue: Model biased toward negative values")
    print("   - Solution: Balance training or use property-aware sampling")
    
    print("\n5. PROPERTY CONDITION NOT AFFECTING LOSS:")
    print("   - Current: Loss is same whether property condition is used or not")
    print("   - Issue: Model has no incentive to use property condition")
    print("   - Solution: Add property prediction to loss or property-aware loss")
    
    print("\n" + "=" * 70)
    print("4. RECOMMENDATIONS")
    print("=" * 70)
    
    print("\nTo make diffusion model learn property conditioning:")
    print("\nA. ADD PROPERTY PREDICTION LOSS:")
    print("   - Predict property from generated structure")
    print("   - Add loss term: |predicted_property - target_property|")
    print("   - This explicitly rewards property matching")
    
    print("\nB. REDUCE PROPERTY DROPOUT:")
    print("   - Current: 25%")
    print("   - Try: 10-15% (less dropout = stronger conditioning)")
    
    print("\nC. PROPERTY-AWARE LOSS WEIGHTING:")
    print("   - Weight loss by property error")
    print("   - Structures far from target property get higher loss")
    
    print("\nD. TWO-STAGE TRAINING:")
    print("   - Stage 1: Train structure generation")
    print("   - Stage 2: Fine-tune with property conditioning")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    analyze_training_conditioning()