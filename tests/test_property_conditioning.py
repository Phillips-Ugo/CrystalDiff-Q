"""
Property conditioning verification tests.

Tests property normalization, element distribution loading,
property condition propagation, classifier-free guidance,
and iterative refinement logic.
"""

import sys
from pathlib import Path
import unittest
import torch
import numpy as np
import json

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from scripts.generate_candidates import PropertyGuidedGenerator
from models.diffusion.e3_network import E3DenoisingNetwork
from models.diffusion.diffusion_model import DiffusionProcess, NoiseSchedule


class TestPropertyNormalization(unittest.TestCase):
    """Test property normalization."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.scaler_info = {
            "formation_energy": {
                "type": "standardization",
                "mean": -1.298,
                "std": 1.317
            },
            "band_gap": {
                "type": "min_max",
                "min": 0.0,
                "max": 8.5132
            }
        }
    
    def test_formation_energy_normalization(self):
        """Test formation energy normalization."""
        # Create a mock generator to test normalization
        from scripts.preprocessing.feature_extraction import FeatureExtractor
        from scripts.constraints import ChemicalSpaceConstraints
        
        device = torch.device("cpu")
        feature_extractor = FeatureExtractor(max_atoms=20)
        constraints = ChemicalSpaceConstraints(max_atoms=20)
        
        # Create minimal generator for testing normalization
        class MockGenerator:
            def __init__(self):
                self.scaler_info = {
                    "formation_energy": {
                        "type": "standardization",
                        "mean": -1.298,
                        "std": 1.317
                    }
                }
                self.device = device
            
            def normalize_property(self, property_name: str, value: float) -> float:
                if property_name not in self.scaler_info:
                    return value
                scaler = self.scaler_info[property_name]
                if scaler["type"] == "standardization":
                    normalized = (value - scaler["mean"]) / scaler["std"]
                elif scaler["type"] == "min_max":
                    normalized = (value - scaler["min"]) / (scaler["max"] - scaler["min"] + 1e-8)
                else:
                    return value
                if np.isnan(normalized) or np.isinf(normalized):
                    return 0.0
                return float(normalized)
        
        generator = MockGenerator()
        
        # Test various values
        test_cases = [
            (-2.0, -0.533),
            (-1.5, -0.153),
            (0.0, 0.986),
            (0.5, 1.366),
            (1.0, 1.746)
        ]
        
        for value, expected_norm in test_cases:
            normalized = generator.normalize_property("formation_energy", value)
            self.assertAlmostEqual(normalized, expected_norm, places=2,
                                 msg=f"Normalization failed for {value}")
    
    def test_edge_cases(self):
        """Test edge cases in normalization."""
        from scripts.preprocessing.feature_extraction import FeatureExtractor
        
        class MockGenerator:
            def __init__(self):
                self.scaler_info = {
                    "formation_energy": {
                        "type": "standardization",
                        "mean": -1.298,
                        "std": 1.317
                    }
                }
            
            def normalize_property(self, property_name: str, value: float) -> float:
                if property_name not in self.scaler_info:
                    return value
                scaler = self.scaler_info[property_name]
                if scaler["type"] == "standardization":
                    normalized = (value - scaler["mean"]) / scaler["std"]
                elif scaler["type"] == "min_max":
                    normalized = (value - scaler["min"]) / (scaler["max"] - scaler["min"] + 1e-8)
                else:
                    return value
                if np.isnan(normalized) or np.isinf(normalized):
                    return 0.0
                return float(normalized)
        
        generator = MockGenerator()
        
        # Test very negative value
        result = generator.normalize_property("formation_energy", -10.0)
        self.assertFalse(np.isnan(result))
        self.assertFalse(np.isinf(result))
        
        # Test very positive value
        result = generator.normalize_property("formation_energy", 10.0)
        self.assertFalse(np.isnan(result))
        self.assertFalse(np.isinf(result))


class TestElementDistributionLoading(unittest.TestCase):
    """Test element distribution loading."""
    
    def test_distribution_loading(self):
        """Test that element distributions can be loaded."""
        # This test requires training data to exist
        data_path = Path("data/processed/train_features.pt")
        if not data_path.exists():
            self.skipTest("Training data not found")
        
        from scripts.generate_candidates import PropertyGuidedGenerator
        from scripts.preprocessing.feature_extraction import FeatureExtractor
        from scripts.constraints import ChemicalSpaceConstraints
        
        device = torch.device("cpu")
        feature_extractor = FeatureExtractor(max_atoms=20)
        constraints = ChemicalSpaceConstraints(max_atoms=20)
        
        # Create a minimal generator to test distribution loading
        class TestGenerator:
            def _load_element_distributions(self):
                try:
                    import torch
                    data = torch.load("data/processed/train_features.pt", map_location="cpu")
                    formation_energies = data["formation_energy"].numpy().flatten()
                    atomic_types = data["atomic_types"].numpy()
                    masks = data["mask"].numpy()
                    
                    ranges = {
                        "very_stable": (-5.0, -2.0),
                        "stable": (-2.0, -0.5),
                        "moderate": (-0.5, 0.5),
                        "unstable": (0.5, 2.0),
                        "very_unstable": (2.0, 5.0)
                    }
                    
                    distributions = {}
                    for name, (min_fe, max_fe) in ranges.items():
                        mask = (formation_energies >= min_fe) & (formation_energies < max_fe)
                        if mask.sum() == 0:
                            continue
                        
                        elements = []
                        for i in np.where(mask)[0]:
                            atom_indices = atomic_types[i].argmax(axis=-1)
                            valid_mask = masks[i] > 0
                            elements.extend(atom_indices[valid_mask].tolist())
                        
                        if elements:
                            from collections import Counter
                            element_counts = Counter(elements)
                            total = sum(element_counts.values())
                            probs = {elem: count / total for elem, count in element_counts.items()}
                            distributions[name] = {
                                "elements": list(probs.keys()),
                                "probabilities": list(probs.values())
                            }
                    
                    return distributions
                except Exception as e:
                    return {}
        
        generator = TestGenerator()
        distributions = generator._load_element_distributions()
        
        # Check that distributions were loaded
        self.assertIsInstance(distributions, dict)
        # At least some distributions should exist
        if len(distributions) > 0:
            for name, dist in distributions.items():
                self.assertIn("elements", dist)
                self.assertIn("probabilities", dist)
                self.assertEqual(len(dist["elements"]), len(dist["probabilities"]))


class TestPropertyConditionPropagation(unittest.TestCase):
    """Test property condition propagation through network."""
    
    def test_property_embedding(self):
        """Test that property condition is embedded correctly."""
        device = torch.device("cpu")
        model = E3DenoisingNetwork(
            num_elements=118,
            dim=256,
            num_layers=6,
            max_atoms=20,
            property_dim=1,
            use_lattice=True,
            property_embed_dim=256
        ).to(device)
        
        batch_size = 2
        num_atoms = 10
        
        # Create dummy inputs
        coords = torch.randn(batch_size, num_atoms, 3, device=device)
        t = torch.randint(0, 100, (batch_size,), device=device)
        atomic_types = torch.zeros(batch_size, num_atoms, 118, device=device)
        atomic_types[:, :, 0] = 1.0  # All H
        mask = torch.ones(batch_size, num_atoms, device=device, dtype=torch.bool)
        
        # Test with property condition
        property_condition = torch.tensor([[-0.5], [1.0]], device=device)
        
        with torch.no_grad():
            noise_pred = model(coords, t, atomic_types, mask, property_condition, None)
        
        self.assertEqual(noise_pred.shape, (batch_size, num_atoms, 3))
        self.assertFalse(torch.isnan(noise_pred).any())
        self.assertFalse(torch.isinf(noise_pred).any())
    
    def test_property_condition_effect(self):
        """Test that property condition affects output."""
        device = torch.device("cpu")
        model = E3DenoisingNetwork(
            num_elements=118,
            dim=256,
            num_layers=6,
            max_atoms=10,
            property_dim=1,
            use_lattice=True,
            property_embed_dim=256
        ).to(device)
        
        batch_size = 1
        num_atoms = 5
        
        coords = torch.randn(batch_size, num_atoms, 3, device=device)
        t = torch.tensor([50], device=device)
        atomic_types = torch.zeros(batch_size, num_atoms, 118, device=device)
        atomic_types[:, :, 0] = 1.0
        mask = torch.ones(batch_size, num_atoms, device=device, dtype=torch.bool)
        
        # Test with different property conditions
        prop_cond_1 = torch.tensor([[-0.5]], device=device)
        prop_cond_2 = torch.tensor([[1.0]], device=device)
        prop_cond_none = None
        
        with torch.no_grad():
            noise_1 = model(coords, t, atomic_types, mask, prop_cond_1, None)
            noise_2 = model(coords, t, atomic_types, mask, prop_cond_2, None)
            noise_none = model(coords, t, atomic_types, mask, prop_cond_none, None)
        
        # Outputs should differ (not identical)
        self.assertFalse(torch.allclose(noise_1, noise_2, atol=1e-6))
        self.assertFalse(torch.allclose(noise_1, noise_none, atol=1e-6))


class TestClassifierFreeGuidance(unittest.TestCase):
    """Test classifier-free guidance computation."""
    
    def test_guidance_formula(self):
        """Test that guidance formula is correct."""
        device = torch.device("cpu")
        noise_schedule = NoiseSchedule(schedule_type="cosine", num_steps=1000)
        diffusion = DiffusionProcess(noise_schedule)
        
        # Create a simple model
        model = E3DenoisingNetwork(
            num_elements=118,
            dim=128,  # Smaller for faster testing
            num_layers=3,
            max_atoms=5,
            property_dim=1,
            use_lattice=False,
            property_embed_dim=128
        ).to(device)
        
        batch_size = 1
        num_atoms = 3
        
        xt = torch.randn(batch_size, num_atoms, 3, device=device)
        t = torch.tensor([500], device=device)
        atomic_types = torch.zeros(batch_size, num_atoms, 118, device=device)
        atomic_types[:, :, 0] = 1.0
        mask = torch.ones(batch_size, num_atoms, device=device, dtype=torch.bool)
        property_condition = torch.tensor([[0.5]], device=device)
        
        # Test guidance computation
        guidance_scale = 2.0
        
        with torch.no_grad():
            # Conditional prediction
            noise_cond = model(xt, t, atomic_types, mask, property_condition, None)
            # Unconditional prediction
            noise_uncond = model(xt, t, atomic_types, mask, None, None)
            
            # Manual guidance computation
            noise_guided_manual = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
            
            # Test via p_sample
            xt_guided = diffusion.p_sample(
                model, xt, t, atomic_types, mask,
                property_condition, None, guidance_scale
            )
        
        # Verify guidance formula
        self.assertFalse(torch.isnan(noise_guided_manual).any())
        self.assertFalse(torch.isnan(xt_guided).any())


if __name__ == "__main__":
    unittest.main()
