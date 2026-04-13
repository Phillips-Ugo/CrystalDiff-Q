"""Analyze V4 model results and compare with previous versions."""
import json
from pathlib import Path

def analyze_results(metadata_path, name):
    """Analyze generation results."""
    with open(metadata_path, "r") as f:
        data = json.load(f)
    
    if not data:
        return None
    
    target = data[0]["target_value"]
    predictions = [c["predictions"]["formation_energy"] for c in data]
    errors = [abs(p - target) for p in predictions]
    sign_matches = sum(1 for p in predictions if (target < 0) == (p < 0))
    
    return {
        "name": name,
        "target": target,
        "predictions": predictions,
        "errors": errors,
        "avg_error": sum(errors) / len(errors),
        "min_error": min(errors),
        "max_error": max(errors),
        "sign_match_rate": sign_matches / len(predictions) * 100,
        "sign_matches": sign_matches,
        "negative_predictions": sum(1 for p in predictions if p < 0)
    }

# Analyze all test results
print("=" * 70)
print("V4 MODEL RESULTS ANALYSIS")
print("=" * 70)

results_v4 = analyze_results("results/test_v4_final/candidates_metadata.json", "V4 (All Fixes)")
results_v3 = analyze_results("results/test_fixed_architecture/candidates_metadata.json", "V3 (Fixed Arch)")
results_old = analyze_results("results/test_optimized/candidates_metadata.json", "Old (No Fixes)")

if results_v4:
    print(f"\n{results_v4['name']}:")
    print(f"  Target: {results_v4['target']:.2f} eV/atom")
    print(f"  Predictions: {[f'{p:.2f}' for p in results_v4['predictions']]}")
    print(f"  Sign matches: {results_v4['sign_matches']}/{len(results_v4['predictions'])} ({results_v4['sign_match_rate']:.1f}%)")
    print(f"  Negative predictions: {results_v4['negative_predictions']}/{len(results_v4['predictions'])}")
    print(f"  Avg error: {results_v4['avg_error']:.2f} eV/atom")
    print(f"  Min error: {results_v4['min_error']:.2f} eV/atom")
    print(f"  Max error: {results_v4['max_error']:.2f} eV/atom")

print("\n" + "=" * 70)
print("COMPARISON")
print("=" * 70)

if results_v4 and results_old:
    print(f"\nSign Match Rate:")
    print(f"  Old: {results_old['sign_match_rate']:.1f}%")
    print(f"  V4:  {results_v4['sign_match_rate']:.1f}%")
    print(f"  Change: {results_v4['sign_match_rate'] - results_old['sign_match_rate']:.1f}%")
    
    print(f"\nAverage Error:")
    print(f"  Old: {results_old['avg_error']:.2f} eV/atom")
    print(f"  V4:  {results_v4['avg_error']:.2f} eV/atom")
    print(f"  Change: {results_v4['avg_error'] - results_old['avg_error']:.2f} eV/atom")
    
    print(f"\nNegative Predictions:")
    print(f"  Old: {results_old['negative_predictions']}/{len(results_old['predictions'])}")
    print(f"  V4:  {results_v4['negative_predictions']}/{len(results_v4['predictions'])}")

print("\n" + "=" * 70)
