"""Comprehensive analysis of property conditioning improvements."""
import json
import numpy as np
from pathlib import Path

# Load results
metadata_path = Path("results/generated/candidates_metadata.json")
if metadata_path.exists():
    with open(metadata_path, "r") as f:
        data = json.load(f)
    
    # Load scaler info
    with open("data/processed/scaler_info.json", "r") as f:
        scaler = json.load(f)
    
    fe_mean = scaler["formation_energy"]["mean"]
    fe_std = scaler["formation_energy"]["std"]
    
    print("=" * 80)
    print("COMPREHENSIVE PROPERTY CONDITIONING ANALYSIS")
    print("=" * 80)
    
    # Filter valid predictions
    valid_predictions = []
    for c in data:
        fe = c["predictions"].get("formation_energy")
        if fe is not None and not (isinstance(fe, float) and (np.isnan(fe) or np.isinf(fe))):
            valid_predictions.append(c)
    
    if valid_predictions:
        fe_values = [c["predictions"]["formation_energy"] for c in valid_predictions]
        errors = [abs(c["predictions"]["formation_energy"] - c["target_value"]) for c in valid_predictions]
        target = valid_predictions[0]["target_value"]
        
        # Normalized values
        target_norm = (target - fe_mean) / fe_std
        fe_norm = [(fe - fe_mean) / fe_std for fe in fe_values]
        
        print(f"\n1. DATA QUALITY")
        print(f"   Total Generated: {len(data)}")
        print(f"   Valid Predictions: {len(valid_predictions)} ({len(valid_predictions)/len(data)*100:.1f}%)")
        print(f"   NaN/Inf Count: {len(data) - len(valid_predictions)}")
        
        print(f"\n2. PROPERTY STATISTICS")
        print(f"   Target: {target:.4f} eV/atom (normalized: {target_norm:.4f})")
        print(f"   Generated Range: {min(fe_values):.4f} to {max(fe_values):.4f} eV/atom")
        print(f"   Generated Normalized: {min(fe_norm):.4f} to {max(fe_norm):.4f}")
        print(f"   Mean: {np.mean(fe_values):.4f} eV/atom")
        print(f"   Std: {np.std(fe_values):.4f} eV/atom")
        
        print(f"\n3. ERROR ANALYSIS")
        print(f"   Mean Error: {np.mean(errors):.4f} eV/atom")
        print(f"   Min Error: {np.min(errors):.4f} eV/atom")
        print(f"   Max Error: {np.max(errors):.4f} eV/atom")
        print(f"   Median Error: {np.median(errors):.4f} eV/atom")
        print(f"   Normalized Mean Error: {np.mean([abs(fn - target_norm) for fn in fe_norm]):.4f} std dev")
        
        print(f"\n4. IMPROVEMENT METRICS")
        gap = abs(target_norm - np.mean(fe_norm))
        print(f"   Gap from Target: {gap:.4f} standard deviations")
        print(f"   Improvement Needed: {gap:.2f}x reduction to reach target")
        
        # Check if any are close
        close_threshold = 0.5  # eV/atom
        close_count = sum(1 for e in errors if e < close_threshold)
        print(f"   Candidates within {close_threshold} eV/atom: {close_count}/{len(valid_predictions)} ({close_count/len(valid_predictions)*100:.1f}%)")
        
        print(f"\n5. TOP 5 CANDIDATES")
        sorted_candidates = sorted(valid_predictions, key=lambda x: abs(x["predictions"]["formation_energy"] - x["target_value"]))
        for i, c in enumerate(sorted_candidates[:5], 1):
            fe = c["predictions"]["formation_energy"]
            error = abs(fe - target)
            bg = c["predictions"].get("band_gap", "N/A")
            print(f"   {i}. {c['formula']} ({c['num_atoms']} atoms)")
            print(f"      FE: {fe:.4f} eV/atom (error: {error:.4f})")
            if bg != "N/A":
                print(f"      Bandgap: {bg:.4f} eV")
        
        print(f"\n6. DIAGNOSIS")
        if gap > 2.0:
            print(f"   [ISSUE] Large gap ({gap:.2f} std dev) - property conditioning needs improvement")
        elif gap > 1.0:
            print(f"   [WARNING] Moderate gap ({gap:.2f} std dev) - can be improved")
        else:
            print(f"   [OK] Small gap ({gap:.2f} std dev) - good property conditioning")
        
        if np.mean(errors) > 2.0:
            print(f"   [ISSUE] High mean error ({np.mean(errors):.2f} eV/atom)")
        else:
            print(f"   [OK] Reasonable mean error ({np.mean(errors):.2f} eV/atom)")
        
        print(f"\n7. RECOMMENDATIONS")
        if gap > 2.0:
            print(f"   - Increase guidance scale further (try 5.0-7.0)")
            print(f"   - Use more refinement steps (try 7-10)")
            print(f"   - Implement stronger predictor-guided adjustment")
            print(f"   - Consider retraining diffusion model with stronger property conditioning")
        elif gap > 1.0:
            print(f"   - Fine-tune guidance scale")
            print(f"   - Increase refinement iterations")
            print(f"   - Improve element sampling strategy")
        else:
            print(f"   - System is performing well!")
            print(f"   - Minor tuning may further improve results")
        
    print("\n" + "=" * 80)
else:
    print("No metadata file found.")
