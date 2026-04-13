"""Analyze V6 test results and compare with V5."""
import json
import numpy as np

print("=" * 70)
print("V6 MODEL TEST RESULTS ANALYSIS")
print("=" * 70)

# Load V6 results
v6_results = json.load(open("results/test_v6_best/candidates_metadata.json"))

print("\n1. TEST: Target -1.5 eV/atom")
print("-" * 70)
predictions = [c["predictions"]["formation_energy"] for c in v6_results]
target = v6_results[0]["target_value"]
errors = [abs(p - target) for p in predictions]

print(f"Target: {target} eV/atom")
print(f"Predictions: {[f'{p:.3f}' for p in predictions]}")
print(f"Mean prediction: {np.mean(predictions):.3f} eV/atom")
print(f"Sign match: {sum(1 for p in predictions if p < 0)}/{len(predictions)} ({sum(1 for p in predictions if p < 0)/len(predictions)*100:.1f}%)")
print(f"MAE: {np.mean(errors):.3f} eV/atom")
print(f"RMSE: {np.sqrt(np.mean([e**2 for e in errors])):.3f} eV/atom")

# Compare with V5
print("\n2. COMPARISON WITH V5")
print("-" * 70)
print("V5 Results (property_loss_weight=0.1):")
print("  Mean prediction: 1.691 eV/atom")
print("  Sign match: 0/10 (0.0%)")
print("  MAE: 3.191 eV/atom")

print(f"\nV6 Results (property_loss_weight=1.0):")
print(f"  Mean prediction: {np.mean(predictions):.3f} eV/atom")
print(f"  Sign match: {sum(1 for p in predictions if p < 0)}/{len(predictions)} ({sum(1 for p in predictions if p < 0)/len(predictions)*100:.1f}%)")
print(f"  MAE: {np.mean(errors):.3f} eV/atom")

improvement = 3.191 - np.mean(errors)
sign_improvement = sum(1 for p in predictions if p < 0) - 0

print("\n3. IMPROVEMENT ANALYSIS")
print("-" * 70)
if improvement > 0:
    print(f"[OK] MAE improved by {improvement:.3f} eV/atom")
else:
    print(f"[!] MAE worsened by {abs(improvement):.3f} eV/atom")

if sign_improvement > 0:
    print(f"[OK] Sign match improved: {sign_improvement} more negative predictions")
else:
    print(f"[X] Sign match: Still {sum(1 for p in predictions if p < 0)}/{len(predictions)} negative predictions")

print("\n4. CONCLUSION")
print("-" * 70)
if all(p > 0 for p in predictions):
    print("[X] CRITICAL ISSUE: All predictions still positive despite negative target")
    print("   Increasing property_loss_weight to 1.0 did NOT fix the sign issue")
    print("   Property loss is high (1.32-1.37), suggesting property matching is difficult")
else:
    print("[OK] Some improvement: Negative predictions generated")
    print(f"   Sign match rate: {sum(1 for p in predictions if p < 0)/len(predictions)*100:.1f}%")

print("\n" + "=" * 70)
