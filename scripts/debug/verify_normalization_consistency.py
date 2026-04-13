"""Verify normalization consistency between training and inference."""
import json
import sys
from pathlib import Path
import torch
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

def verify_normalization():
    """Verify normalization is consistent."""
    print("=" * 70)
    print("NORMALIZATION CONSISTENCY VERIFICATION")
    print("=" * 70)
    
    # Load scaler info
    scaler_path = Path("data/processed/scaler_info.json")
    if not scaler_path.exists():
        print(f"ERROR: Scaler info not found at {scaler_path}")
        return False
    
    with open(scaler_path, "r") as f:
        scaler_info = json.load(f)
    
    print("\nScaler Information:")
    for prop_name, scaler in scaler_info.items():
        print(f"\n{prop_name}:")
        print(f"  Type: {scaler['type']}")
        if scaler['type'] == 'standardization':
            print(f"  Mean: {scaler['mean']:.6f}")
            print(f"  Std: {scaler['std']:.6f}")
        elif scaler['type'] == 'min_max':
            print(f"  Min: {scaler['min']:.6f}")
            print(f"  Max: {scaler['max']:.6f}")
    
    # Load training data to check actual ranges
    train_path = Path("data/processed/train_features.pt")
    if train_path.exists():
        print("\n" + "=" * 70)
        print("TRAINING DATA ANALYSIS")
        print("=" * 70)
        
        data = torch.load(train_path, map_location='cpu')
        # Check data structure
        if 'targets' in data:
            if isinstance(data['targets'], dict):
                formation_energies = data['targets']['formation_energy'].numpy()
            else:
                # Try direct access
                formation_energies = data['formation_energy'].numpy() if 'formation_energy' in data else None
        elif 'formation_energy' in data:
            formation_energies = data['formation_energy'].numpy()
        else:
            print("  WARNING: Could not find formation_energy in training data")
            formation_energies = None
        
        if formation_energies is None:
            print("  Skipping normalization check - data structure not recognized")
            return True
        
        print(f"\nFormation Energy Statistics:")
        print(f"  Min: {formation_energies.min():.6f}")
        print(f"  Max: {formation_energies.max():.6f}")
        print(f"  Mean: {formation_energies.mean():.6f}")
        print(f"  Std: {formation_energies.std():.6f}")
        
        # Check normalization
        if 'formation_energy' in scaler_info:
            scaler = scaler_info['formation_energy']
            if scaler['type'] == 'standardization':
                normalized = (formation_energies - scaler['mean']) / scaler['std']
                print(f"\nNormalized Formation Energy Statistics:")
                print(f"  Min: {normalized.min():.6f}")
                print(f"  Max: {normalized.max():.6f}")
                print(f"  Mean: {normalized.mean():.6f}")
                print(f"  Std: {normalized.std():.6f}")
                
                # Check if normalization is correct
                expected_mean = 0.0
                expected_std = 1.0
                mean_diff = abs(normalized.mean() - expected_mean)
                std_diff = abs(normalized.std() - expected_std)
                
                print(f"\nNormalization Check:")
                print(f"  Mean difference: {mean_diff:.6f} (expected ~0.0)")
                print(f"  Std difference: {std_diff:.6f} (expected ~0.0)")
                
                if mean_diff > 0.01 or std_diff > 0.01:
                    print(f"  [WARNING] Normalization may be incorrect!")
                else:
                    print(f"  [OK] Normalization looks correct")
    
    # Test inference normalization
    print("\n" + "=" * 70)
    print("INFERENCE NORMALIZATION TEST")
    print("=" * 70)
    
    # Simulate normalization function
    def normalize_property(property_name: str, value: float) -> float:
        if property_name not in scaler_info:
            return value
        scaler = scaler_info[property_name]
        if scaler["type"] == "standardization":
            normalized = (value - scaler["mean"]) / scaler["std"]
        elif scaler["type"] == "min_max":
            normalized = (value - scaler["min"]) / (scaler["max"] - scaler["min"] + 1e-8)
        else:
            return value
        if np.isnan(normalized) or np.isinf(normalized):
            return 0.0
        return float(normalized)
    
    # Test various target values
    test_values = [-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]
    print("\nTest Values Normalization:")
    print(f"{'Original':>12} {'Normalized':>12} {'In Range':>10}")
    print("-" * 36)
    
    if 'formation_energy' in scaler_info:
        scaler = scaler_info['formation_energy']
        if scaler['type'] == 'standardization':
            for val in test_values:
                norm = normalize_property('formation_energy', val)
                in_range = -4.0 <= norm <= 4.0
                print(f"{val:>12.2f} {norm:>12.4f} {str(in_range):>10}")
    
    # Check if target values are in reasonable range
    print("\n" + "=" * 70)
    print("TARGET VALUE ANALYSIS")
    print("=" * 70)
    
    # Check recent generation results
    test_dirs = [
        "results/test_optimized",
        "results/test_optimized_2",
        "results/test_optimized_v2"
    ]
    
    for test_dir in test_dirs:
        metadata_path = Path(test_dir) / "candidates_metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r") as f:
                data = json.load(f)
            
            if data:
                target = data[0]['target_value']
                normalized_target = normalize_property('formation_energy', target)
                predictions = [c['predictions']['formation_energy'] for c in data]
                
                print(f"\n{test_dir}:")
                print(f"  Target: {target:.4f} eV/atom")
                print(f"  Normalized target: {normalized_target:.4f}")
                print(f"  Predictions: {[f'{p:.4f}' for p in predictions]}")
                normalized_preds = [normalize_property('formation_energy', p) for p in predictions]
                print(f"  Normalized predictions: {[f'{p:.4f}' for p in normalized_preds]}")
    
    print("\n" + "=" * 70)
    print("VERIFICATION COMPLETE")
    print("=" * 70)
    
    return True

if __name__ == "__main__":
    verify_normalization()
