"""Analyze improved generation results."""
import json
from pathlib import Path

metadata_path = Path("results/test_improved/candidates_metadata.json")
if metadata_path.exists():
    with open(metadata_path, "r") as f:
        data = json.load(f)
    
    print("=" * 70)
    print("IMPROVED PROPERTY CONDITIONING TEST RESULTS")
    print("=" * 70)
    print(f"\nGenerated {len(data)} candidates")
    target_value = data[0]["target_value"] if data else -1.5
    print(f"Target: formation_energy = {target_value} eV/atom")
    
    print("\n" + "=" * 70)
    print("TOP 10 CANDIDATES")
    print("=" * 70)
    for i, c in enumerate(data[:10], 1):
        pred_fe = c['predictions']['formation_energy']
        error = abs(pred_fe - target_value)
        print(f"{i:2d}. Formation Energy: {pred_fe:7.4f} eV/atom")
        print(f"    Error: {error:7.4f} eV/atom")
        print(f"    Formula: {c['formula']}")
        print(f"    Atoms: {c['num_atoms']}")
        print()
    
    # Calculate statistics
    errors = [abs(c['predictions']['formation_energy'] - target_value) for c in data]
    avg_error = sum(errors) / len(errors)
    min_error = min(errors)
    max_error = max(errors)
    values = [c['predictions']['formation_energy'] for c in data]
    
    print("=" * 70)
    print("STATISTICS")
    print("=" * 70)
    print(f"Average error: {avg_error:.4f} eV/atom")
    print(f"Minimum error: {min_error:.4f} eV/atom")
    print(f"Maximum error: {max_error:.4f} eV/atom")
    print(f"Predicted value range: [{min(values):.4f}, {max(values):.4f}]")
    print(f"Candidates within 0.5 eV: {sum(1 for e in errors if e < 0.5)}/{len(errors)}")
    print(f"Candidates within 1.0 eV: {sum(1 for e in errors if e < 1.0)}/{len(errors)}")
    print(f"Candidates within 2.0 eV: {sum(1 for e in errors if e < 2.0)}/{len(errors)}")
    
    # Compare to previous results
    print("\n" + "=" * 70)
    print("COMPARISON WITH PREVIOUS TESTS")
    print("=" * 70)
    print("Previous test (target -2.0): Average error ~3.64 eV/atom")
    print("Previous test (target 0.5):  Average error ~1.32 eV/atom")
    print(f"Current test (target {target_value}): Average error {avg_error:.4f} eV/atom")
    print("=" * 70)
else:
    print("Metadata file not found!")
