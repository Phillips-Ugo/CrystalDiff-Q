"""Trace property condition flow during actual generation."""
import sys
from pathlib import Path
import torch
import numpy as np
import json

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from scripts.generate_candidates import PropertyGuidedGenerator
from models.predictor.transformer_predictor import TransformerPredictor
from models.diffusion.e3_network import E3DenoisingNetwork
from models.diffusion.diffusion_model import DiffusionProcess, NoiseSchedule
from scripts.constraints import ChemicalSpaceConstraints
from scripts.preprocessing.feature_extraction import FeatureExtractor

def trace_generation():
    """Trace property condition during generation."""
    print("=" * 70)
    print("TRACING PROPERTY FLOW DURING GENERATION")
    print("=" * 70)
    
    device = torch.device('cpu')
    
    # Load scaler
    with open("data/processed/scaler_info.json", "r") as f:
        scaler_info = json.load(f)
    
    # Create generator
    predictor = None  # We'll skip predictor for now
    diffusion_model = None
    diffusion_process = None
    constraints = ChemicalSpaceConstraints(max_atoms=20)
    feature_extractor = FeatureExtractor(max_atoms=20)
    
    gen = PropertyGuidedGenerator(
        predictor, diffusion_model, diffusion_process,
        constraints, feature_extractor, device, scaler_info
    )
    
    # Test normalization
    print("\n1. NORMALIZATION TEST")
    print("-" * 70)
    
    test_targets = [-2.0, -1.5, -1.0]
    print(f"\n{'Target':>10} {'Normalized':>15} {'Sign OK':>10}")
    print("-" * 37)
    
    for target in test_targets:
        norm = gen.normalize_property('formation_energy', target)
        sign_ok = (target < 0) == (norm < 0)
        print(f"{target:>10.2f} {norm:>15.4f} {'Yes' if sign_ok else 'No':>10}")
    
    # Check what happens during iterative refinement
    print("\n" + "=" * 70)
    print("2. ITERATIVE REFINEMENT SIMULATION")
    print("-" * 70)
    
    target = -1.5
    normalized_target = gen.normalize_property('formation_energy', target)
    
    print(f"\nTarget: {target} eV/atom")
    print(f"Normalized: {normalized_target:.4f}")
    print(f"Sign preserved: {(target < 0) == (normalized_target < 0)}")
    
    # Simulate what happens if predictions are positive
    print("\nSimulating iterative refinement:")
    print("(Assuming initial prediction is positive)")
    
    initial_prediction = 1.5  # Typical positive prediction
    error = abs(initial_prediction - target)
    error_direction = 1 if initial_prediction > target else -1
    
    print(f"\nInitial prediction: {initial_prediction} eV/atom")
    print(f"Error: {error:.2f} eV/atom")
    print(f"Error direction: {error_direction}")
    
    # Check correction logic
    if error > 3.0:
        correction_factor = 2.5
    elif error > 2.0:
        correction_factor = 2.0
    elif error > 1.5:
        correction_factor = 1.5
    else:
        correction_factor = 1.0
    
    corrected_target = target - error_direction * error * correction_factor
    corrected_normalized = gen.normalize_property('formation_energy', corrected_target)
    
    print(f"\nCorrection factor: {correction_factor}")
    print(f"Corrected target: {corrected_target:.2f} eV/atom")
    print(f"Corrected normalized: {corrected_normalized:.4f}")
    print(f"Sign preserved: {(corrected_target < 0) == (corrected_normalized < 0)}")
    
    print("\n" + "=" * 70)
    print("3. PROPERTY CONDITION RANGE ANALYSIS")
    print("-" * 70)
    
    # Check what normalized values are actually used
    print("\nNormalized property condition values that would be used:")
    print(f"  Target -2.0: {gen.normalize_property('formation_energy', -2.0):.4f}")
    print(f"  Target -1.5: {gen.normalize_property('formation_energy', -1.5):.4f}")
    print(f"  Target -1.0: {gen.normalize_property('formation_energy', -1.0):.4f}")
    
    # Check if these are in reasonable range for the model
    print("\nThese normalized values should be passed to the diffusion model")
    print("as property conditions.")
    
    print("\n" + "=" * 70)
    print("4. POTENTIAL ISSUES")
    print("-" * 70)
    
    print("\nPossible reasons sign matching still fails:")
    print("  1. Model may not have learned strong property conditioning")
    print("  2. Property signal may still be too weak despite increased weights")
    print("  3. Iterative refinement may not be aggressive enough")
    print("  4. Classifier-free guidance may need higher scale")
    print("  5. Model may need more training with property conditioning")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    trace_generation()
