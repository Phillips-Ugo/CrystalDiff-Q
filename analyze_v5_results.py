"""Analyze V5 test results and compare with previous models."""
import json
from pathlib import Path
import numpy as np

print("=" * 70)
print("V5 MODEL TEST RESULTS ANALYSIS")
print("=" * 70)

# Load V5 results
v5_neg15 = json.load(open("results/test_v5_property_loss/candidates_metadata.json"))
v5_neg20 = json.load(open("results/test_v5_property_loss_neg2/candidates_metadata.json"))

print("\n1. TEST: Target -1.5 eV/atom")
print("-" * 70)
predictions_neg15 = [c["predictions"]["formation_energy"] for c in v5_neg15]
target_neg15 = v5_neg15[0]["target_value"]
errors_neg15 = [abs(p - target_neg15) for p in predictions_neg15]

print(f"Target: {target_neg15} eV/atom")
print(f"Predictions: {[f'{p:.3f}' for p in predictions_neg15]}")
print(f"Mean prediction: {np.mean(predictions_neg15):.3f} eV/atom")
print(f"Sign match: {sum(1 for p in predictions_neg15 if p < 0)}/{len(predictions_neg15)} ({sum(1 for p in predictions_neg15 if p < 0)/len(predictions_neg15)*100:.1f}%)")
print(f"MAE: {np.mean(errors_neg15):.3f} eV/atom")

print("\n2. TEST: Target -2.0 eV/atom")
print("-" * 70)
predictions_neg20 = [c["predictions"]["formation_energy"] for c in v5_neg20]
target_neg20 = v5_neg20[0]["target_value"]
errors_neg20 = [abs(p - target_neg20) for p in predictions_neg20]

print(f"Target: {target_neg20} eV/atom")
print(f"Predictions: {[f'{p:.3f}' for p in predictions_neg20]}")
print(f"Mean prediction: {np.mean(predictions_neg20):.3f} eV/atom")
print(f"Sign match: {sum(1 for p in predictions_neg20 if p < 0)}/{len(predictions_neg20)} ({sum(1 for p in predictions_neg20 if p < 0)/len(predictions_neg20)*100:.1f}%)")
print(f"MAE: {np.mean(errors_neg20):.3f} eV/atom")

print("\n3. KEY FINDINGS")
print("-" * 70)
all_predictions = predictions_neg15 + predictions_neg20
all_targets = [target_neg15] * len(predictions_neg15) + [target_neg20] * len(predictions_neg20)
negative_targets = [t for t in all_targets if t < 0]
negative_predictions = [p for p, t in zip(all_predictions, all_targets) if t < 0]

print(f"Total negative targets: {len(negative_targets)}")
print(f"Negative predictions: {sum(1 for p in negative_predictions if p < 0)}")
print(f"Sign match rate: {sum(1 for p in negative_predictions if p < 0)/len(negative_predictions)*100:.1f}%")
print(f"All predictions positive: {all(p > 0 for p in all_predictions)}")

print("\n4. COMPARISON WITH PREVIOUS MODELS")
print("-" * 70)
print("V3 (original): ~3.0 eV/atom error, 0% sign match")
print("V4 (fixed arch): ~3.18 eV/atom error, sign match TBD")
print(f"V5 (property loss): {np.mean(errors_neg15 + errors_neg20):.3f} eV/atom error, {sum(1 for p in negative_predictions if p < 0)/len(negative_predictions)*100:.1f}% sign match")

print("\n5. CONCLUSION")
print("-" * 70)
if all(p > 0 for p in all_predictions):
    print("[X] CRITICAL ISSUE: All predictions are positive despite negative targets")
    print("   Property prediction loss did NOT fix the sign issue")
    print("   Model still cannot generate structures with negative formation energies")
else:
    print("[OK] Some negative predictions generated")
    print(f"   Sign match rate: {sum(1 for p in negative_predictions if p < 0)/len(negative_predictions)*100:.1f}%")

print("\n" + "=" * 70)
