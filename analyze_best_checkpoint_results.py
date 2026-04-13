"""Analyze results from best checkpoint testing."""
import json
from pathlib import Path
import numpy as np

def analyze_results(metadata_path, test_name):
    """Analyze generation results."""
    with open(metadata_path, "r") as f:
        data = json.load(f)
    
    if not data:
        print(f"{test_name}: No data found")
        return None
    
    target = data[0]["target_value"]
    predictions = [c["predictions"]["formation_energy"] for c in data]
    errors = [abs(p - target) for p in predictions]
    
    # Sign matching
    sign_matches = sum(1 for p in predictions if (target < 0) == (p < 0))
    sign_match_rate = sign_matches / len(predictions) * 100
    
    # Statistics
    avg_error = np.mean(errors)
    min_error = np.min(errors)
    max_error = np.max(errors)
    std_error = np.std(errors)
    
    # Success rates
    within_05 = sum(1 for e in errors if e < 0.5)
    within_10 = sum(1 for e in errors if e < 1.0)
    within_20 = sum(1 for e in errors if e < 2.0)
    
    results = {
        "test_name": test_name,
        "target": target,
        "num_candidates": len(data),
        "predictions": predictions,
        "errors": errors,
        "avg_error": avg_error,
        "min_error": min_error,
        "max_error": max_error,
        "std_error": std_error,
        "sign_match_rate": sign_match_rate,
        "sign_matches": sign_matches,
        "within_05": within_05,
        "within_10": within_10,
        "within_20": within_20
    }
    
    print("=" * 70)
    print(f"{test_name.upper()}")
    print("=" * 70)
    print(f"Target: {target:.4f} eV/atom")
    print(f"Number of candidates: {len(data)}")
    print(f"\nPredicted values:")
    for i, (pred, error) in enumerate(zip(predictions, errors), 1):
        sign_match = "[OK]" if (target < 0) == (pred < 0) else "[X]"
        print(f"  {i:2d}. {pred:8.4f} eV/atom (error: {error:6.4f}) {sign_match}")
    
    print(f"\nError Statistics:")
    print(f"  Average error: {avg_error:.4f} eV/atom")
    print(f"  Min error: {min_error:.4f} eV/atom")
    print(f"  Max error: {max_error:.4f} eV/atom")
    print(f"  Std error: {std_error:.4f} eV/atom")
    
    print(f"\nSign Matching:")
    print(f"  Matches: {sign_matches}/{len(data)} ({sign_match_rate:.1f}%)")
    
    print(f"\nSuccess Rates:")
    print(f"  Within 0.5 eV: {within_05}/{len(data)} ({within_05/len(data)*100:.1f}%)")
    print(f"  Within 1.0 eV: {within_10}/{len(data)} ({within_10/len(data)*100:.1f}%)")
    print(f"  Within 2.0 eV: {within_20}/{len(data)} ({within_20/len(data)*100:.1f}%)")
    print("=" * 70)
    
    return results

# Analyze both test results
print("\n" + "=" * 70)
print("BEST CHECKPOINT TEST RESULTS ANALYSIS")
print("=" * 70 + "\n")

results1 = analyze_results("results/test_best_checkpoint/candidates_metadata.json", 
                          "Test 1: Target -1.5 eV/atom")

print("\n")

results2 = analyze_results("results/test_best_checkpoint_2/candidates_metadata.json", 
                          "Test 2: Target -2.0 eV/atom")

# Summary comparison
print("\n" + "=" * 70)
print("SUMMARY COMPARISON")
print("=" * 70)

if results1 and results2:
    print(f"\nOverall Sign Match Rate: {(results1['sign_match_rate'] + results2['sign_match_rate']) / 2:.1f}%")
    print(f"Overall Average Error: {(results1['avg_error'] + results2['avg_error']) / 2:.4f} eV/atom")
    print(f"\nTest 1 (-1.5 eV/atom):")
    print(f"  Sign match: {results1['sign_match_rate']:.1f}%")
    print(f"  Avg error: {results1['avg_error']:.4f} eV/atom")
    print(f"\nTest 2 (-2.0 eV/atom):")
    print(f"  Sign match: {results2['sign_match_rate']:.1f}%")
    print(f"  Avg error: {results2['avg_error']:.4f} eV/atom")
