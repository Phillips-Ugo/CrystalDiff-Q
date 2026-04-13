"""
Property-guided generation script combining predictor and diffusion model.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import numpy as np
from pymatgen.core import Structure, Lattice
from tqdm import tqdm

from models.predictor.transformer_predictor import TransformerPredictor
from models.diffusion.diffusion_model import DiffusionProcess, NoiseSchedule
from models.diffusion.e3_network import E3DenoisingNetwork
from scripts.constraints import ChemicalSpaceConstraints
from scripts.preprocessing.feature_extraction import FeatureExtractor
from scripts.debug.generation_logger import GenerationLogger
from device_utils import get_device_from_args


class PropertyGuidedGenerator:
    """Property-guided crystal structure generator."""
    
    def __init__(self,
                 predictor_model: TransformerPredictor,
                 diffusion_model: E3DenoisingNetwork,
                 diffusion_process: DiffusionProcess,
                 constraints: ChemicalSpaceConstraints,
                 feature_extractor: FeatureExtractor,
                 device: torch.device,
                 scaler_info: Optional[Dict] = None,
                 diffusion_model_property_dim: int = 1):
        """
        Initialize generator.
        
        Args:
            predictor_model: Trained property predictor.
            diffusion_model: Trained diffusion model.
            diffusion_process: Diffusion process object.
            constraints: Chemical space constraints.
            feature_extractor: Feature extractor for property prediction.
            device: Device to run on.
            scaler_info: Scaler information for property normalization.
            diffusion_model_property_dim: 1 = scalar only; 2 = [normalized_value, sign_bit] for sign conditioning.
        """
        self.predictor = predictor_model.to(device)
        self.predictor.eval()
        
        self.diffusion_model = diffusion_model.to(device)
        self.diffusion_model.eval()
        
        self.diffusion = diffusion_process
        self.constraints = constraints
        self.feature_extractor = feature_extractor
        self.device = device
        self.scaler_info = scaler_info or {}
        self.property_dim = diffusion_model_property_dim
        
        # Load element distributions from training data
        self.element_distributions = self._load_element_distributions()
        
        # Initialize debug logger (optional, can be disabled)
        self.logger = GenerationLogger(output_dir=Path("debug_logs"))
        self.enable_logging = True  # Set to False to disable logging
    
    def sample_initial_structure(self,
                                batch_size: int,
                                num_atoms: int,
                                atomic_types: torch.Tensor,
                                mask: torch.Tensor) -> torch.Tensor:
        """
        Sample initial noisy structure.
        
        Args:
            batch_size: Batch size.
            num_atoms: Number of atoms.
            atomic_types: Atomic types, shape (batch, num_atoms, num_elements).
            mask: Validity mask, shape (batch, num_atoms).
            
        Returns:
            Initial noisy coordinates, shape (batch, num_atoms, 3).
        """
        # Start from pure noise
        coords = torch.randn(batch_size, num_atoms, 3, device=self.device)
        
        # Apply mask
        mask_expanded = mask.unsqueeze(-1)
        coords = coords * mask_expanded
        
        return coords
    
    def _scaler_key(self, property_name: str) -> Optional[str]:
        """Map property name to scaler_info key (e.g. formation_energy)."""
        if property_name in self.scaler_info:
            return property_name
        if property_name == "formation_energy_per_atom" and "formation_energy" in self.scaler_info:
            return "formation_energy"
        return None

    def inverse_transform_property(self, property_name: str, normalized_value: float) -> float:
        """Convert normalized property value to raw space: raw = mean + std * normalized_value."""
        key = self._scaler_key(property_name)
        if key is None:
            return normalized_value
        scaler = self.scaler_info[key]
        if scaler.get("type") != "standardization" or "mean" not in scaler or "std" not in scaler:
            return normalized_value
        if scaler["std"] == 0:
            return float(scaler["mean"])
        return float(scaler["mean"] + scaler["std"] * normalized_value)

    def normalize_property_training_consistent(self, property_name: str, value: float) -> float:
        """Normalize using same formula as training: (value - mean) / std only. Use for diffusion conditioning."""
        key = self._scaler_key(property_name)
        if key is None:
            return value
        scaler = self.scaler_info[key]
        if scaler.get("type") != "standardization" or "mean" not in scaler or "std" not in scaler:
            return value
        if scaler["std"] == 0:
            return 0.0
        return float((value - scaler["mean"]) / scaler["std"])

    def normalize_property(self, property_name: str, value: float) -> float:
        """Normalize property value using scaler info, preserving sign (for display/logging only)."""
        if property_name not in self.scaler_info:
            print(f"Warning: No scaler info for property '{property_name}', returning as-is")
            return value  # Return as-is if no scaler info
        
        scaler = self.scaler_info[property_name]
        original_sign = np.sign(value)
        
        # Validate scaler has required fields
        if scaler["type"] == "standardization":
            if "mean" not in scaler or "std" not in scaler:
                print(f"Warning: Incomplete standardization scaler for '{property_name}'")
                return value
            if scaler["std"] == 0:
                print(f"Warning: Zero std for '{property_name}', returning 0.0")
                return 0.0
            # StandardScaler: (x - mean) / std
            normalized = (value - scaler["mean"]) / scaler["std"]
            
            # CRITICAL FIX: Preserve sign for negative targets
            # If original value is negative but normalized is positive (sign loss),
            # apply sign correction to ensure negative targets stay negative
            if original_sign < 0 and normalized > 0:
                # This happens when value is between mean and 0
                # Use a more negative normalization to preserve sign
                # Shift normalization to ensure negative values stay negative
                normalized = normalized - 0.5  # Shift to make it negative
                if normalized > 0:  # Still positive, use stronger correction
                    normalized = -abs(normalized) - 0.3  # Force negative
        elif scaler["type"] == "min_max":
            if "min" not in scaler or "max" not in scaler:
                print(f"Warning: Incomplete min_max scaler for '{property_name}'")
                return value
            if scaler["max"] == scaler["min"]:
                print(f"Warning: min == max for '{property_name}', returning 0.0")
                return 0.0
            # MinMaxScaler: (x - min) / (max - min)
            normalized = (value - scaler["min"]) / (scaler["max"] - scaler["min"] + 1e-8)
        else:
            print(f"Warning: Unknown scaler type '{scaler['type']}' for '{property_name}'")
            return value
        
        # Final sign check: ensure sign is preserved
        normalized_sign = np.sign(normalized)
        if original_sign != 0 and normalized_sign != 0 and original_sign != normalized_sign:
            # Sign was lost, force correction
            normalized = original_sign * abs(normalized) - 0.2 * original_sign
        
        # Check for NaN/Inf
        if np.isnan(normalized) or np.isinf(normalized):
            print(f"Warning: Normalized value is NaN/Inf for '{property_name}' (input: {value}), using 0.0")
            return 0.0  # Default to zero if invalid
        
        return float(normalized)
    
    def _load_element_distributions(self) -> Dict[str, Dict]:
        """Load whole-composition distributions from training data based on property ranges.
        
        Instead of sampling individual atoms independently, we store complete
        compositions (element lists) from training structures so we can sample
        realistic compositions during generation.
        """
        try:
            import torch
            data_path = Path("data/processed/train_features.pt")
            if not data_path.exists():
                print(f"Warning: Training data not found at {data_path}")
                return {}
            
            data = torch.load(data_path, map_location="cpu")
            formation_energies = data["formation_energy"].numpy().flatten()
            atomic_types = data["atomic_types"].numpy()
            masks = data["mask"].numpy()
            
            # Also extract lattice parameters for sampling later
            if "lattice_parameters" in data:
                self._training_lattice_params = data["lattice_parameters"].numpy()
            else:
                self._training_lattice_params = None
            self._training_formation_energies = formation_energies
            self._training_masks = masks
            
            ranges = {
                "very_stable": (-5.0, -2.0),
                "stable": (-2.0, -0.5),
                "moderate": (-0.5, 0.5),
                "unstable": (0.5, 2.0),
                "very_unstable": (2.0, 5.0)
            }
            
            distributions = {}
            for name, (min_fe, max_fe) in ranges.items():
                range_mask = (formation_energies >= min_fe) & (formation_energies < max_fe)
                count = range_mask.sum()
                
                if count == 0:
                    print(f"Warning: No structures in range {name} ({min_fe} to {max_fe})")
                    continue
                
                compositions = []
                struct_indices = []
                max_distinct_elements = 5
                for i in np.where(range_mask)[0]:
                    atom_indices = atomic_types[i].argmax(axis=-1)
                    valid_mask = masks[i] > 0
                    comp = atom_indices[valid_mask].tolist()
                    if len(comp) > 0 and len(set(comp)) <= max_distinct_elements:
                        compositions.append(comp)
                        struct_indices.append(i)
                
                if not compositions:
                    print(f"Warning: No compositions extracted for range {name}")
                    continue

                total_atoms = sum(len(c) for c in compositions)
                unique_elements = set()
                for c in compositions:
                    unique_elements.update(c)
                
                distributions[name] = {
                    "compositions": compositions,
                    "struct_indices": struct_indices,
                    "count": count,
                    "total_atoms": total_atoms
                }
                print(f"Loaded distribution '{name}': {count} structures, {total_atoms} atoms, "
                      f"{len(unique_elements)} unique elements")
            
            if not distributions:
                print("Warning: No element distributions loaded")
            else:
                print(f"Successfully loaded {len(distributions)} element distributions")
            
            return distributions
        except Exception as e:
            print(f"Warning: Could not load element distributions: {e}")
            import traceback
            traceback.print_exc()
            return {}
    
    def _get_dist_name(self, target_property: str, target_value: float) -> str:
        """Get distribution name for the given target."""
        if target_property == "formation_energy":
            if target_value < -2.0:
                return "very_stable"
            elif target_value < -0.5:
                return "stable"
            elif target_value < 0.5:
                return "moderate"
            elif target_value < 2.0:
                return "unstable"
            else:
                return "very_unstable"
        return "moderate"

    def sample_elements_for_target(self, 
                                   target_property: str,
                                   target_value: float,
                                   num_atoms: int) -> np.ndarray:
        """Sample a whole composition from training data instead of independent atoms."""
        dist_name = self._get_dist_name(target_property, target_value)
        
        if dist_name not in self.element_distributions:
            for fallback in ["stable", "moderate", "unstable"]:
                if fallback in self.element_distributions:
                    dist_name = fallback
                    break
            else:
                return np.random.randint(0, min(50, self.feature_extractor.num_elements), size=num_atoms)
        
        dist = self.element_distributions[dist_name]
        compositions = dist.get("compositions", [])
        if not compositions:
            return np.random.randint(0, min(50, self.feature_extractor.num_elements), size=num_atoms)
        
        # Pick a random real composition from training data
        comp = compositions[np.random.randint(len(compositions))]
        
        # Adjust length to match num_atoms
        if len(comp) == num_atoms:
            result = np.array(comp)
        elif len(comp) > num_atoms:
            result = np.array(comp[:num_atoms])
        else:
            # Repeat the composition pattern to fill
            repeats = (num_atoms // len(comp)) + 1
            result = np.array((comp * repeats)[:num_atoms])
        
        if not hasattr(self, '_sampling_log_count'):
            self._sampling_log_count = 0
        if self._sampling_log_count < 3:
            unique_elems = len(set(result.tolist()))
            print(f"Sampled composition with {num_atoms} atoms, {unique_elems} unique elements "
                  f"from '{dist_name}' (target: {target_value:.2f})")
            self._sampling_log_count += 1
        
        return result
    
    def sample_lattice_for_target(self,
                                  target_property: str,
                                  target_value: float) -> Optional[np.ndarray]:
        """Sample lattice parameters from a training structure in the target range."""
        if not hasattr(self, '_training_lattice_params') or self._training_lattice_params is None:
            return None
        
        dist_name = self._get_dist_name(target_property, target_value)
        if dist_name not in self.element_distributions:
            return None
        
        struct_indices = self.element_distributions[dist_name].get("struct_indices", [])
        if not struct_indices:
            return None
        
        idx = struct_indices[np.random.randint(len(struct_indices))]
        return self._training_lattice_params[idx]
    
    def generate_with_guidance(self,
                              atomic_types: torch.Tensor,
                              mask: torch.Tensor,
                              target_property: str,
                              target_value: float,
                              num_samples: int = 1,
                              guidance_strength: float = 1.0,
                              num_steps: Optional[int] = None,
                              lattice_params: Optional[torch.Tensor] = None,
                              use_iterative_refinement: bool = True,
                              max_refinement_steps: int = 20,
                              guidance_scale: float = 25.0) -> List[Structure]:  # Increased from 15.0 to 25.0 for stronger conditioning
        """
        Generate structures with property guidance.
        
        Args:
            atomic_types: Atomic types, shape (batch, num_atoms, num_elements).
            mask: Validity mask, shape (batch, num_atoms).
            target_property: Property to target ('formation_energy' or 'band_gap').
            target_value: Target property value (in original units).
            num_samples: Number of samples to generate.
            guidance_strength: Strength of property guidance.
            num_steps: Number of diffusion steps. If None, use all steps.
            lattice_params: Optional lattice parameters.
            use_iterative_refinement: Whether to use iterative refinement.
            max_refinement_steps: Maximum refinement iterations.
            guidance_scale: Classifier-free guidance scale (>1.0 for stronger conditioning). Default 8.0.
            
        Returns:
            List of generated Structure objects.
        """
        batch_size = atomic_types.size(0)
        num_atoms = atomic_types.size(1)
        
        # Start logging if enabled
        if self.enable_logging:
            normalized_target_for_log = self.normalize_property(target_property, target_value)
            gen_id = self.logger.start_generation(
                target_property, target_value, normalized_target_for_log,
                num_atoms, batch_size
            )
        
        # Normalize target for diffusion conditioning (training-consistent: (x-mean)/std only)
        normalized_target = self.normalize_property_training_consistent(target_property, target_value)
        
        # Check for NaN/Inf in normalized value
        if np.isnan(normalized_target) or np.isinf(normalized_target):
            print(f"  WARNING: Normalized property value is NaN/Inf. Using 0.0")
            normalized_target = 0.0
        
        # Prepare property condition: scalar only (batch,1) or with sign (batch,2) for sign-conditioned models
        if self.property_dim >= 2:
            sign_bit = 1.0 if target_value < 0 else 0.0
            property_condition = torch.tensor(
                [[normalized_target, sign_bit]], device=self.device, dtype=torch.float32
            ).expand(batch_size, -1)
        else:
            property_condition = torch.tensor(
                [[normalized_target]], device=self.device, dtype=torch.float32
            ).expand(batch_size, -1)
        
        if torch.isnan(property_condition).any() or torch.isinf(property_condition).any():
            print(f"  WARNING: Property condition contains NaN/Inf. Using zeros")
            property_condition = torch.zeros(batch_size, self.property_dim, device=self.device, dtype=torch.float32)
        
        # Generate structures using diffusion with iterative refinement and adaptive guidance
        generated_coords = None
        best_error = float('inf')
        best_coords = None
        adaptive_guidance = guidance_scale  # Initialize adaptive guidance
        
        for refinement_step in range(max_refinement_steps if use_iterative_refinement else 1):
            with torch.no_grad():
                # Reset adaptive guidance at start of each iteration
                if refinement_step == 0:
                    adaptive_guidance = guidance_scale
                
                # Adjust property condition and guidance based on previous predictions if refining
                if refinement_step > 0 and generated_coords is not None:
                    try:
                        temp_coords = generated_coords[0].cpu().detach().numpy()
                        temp_coords = temp_coords - temp_coords.mean(axis=0) + 0.5
                        temp_coords = temp_coords % 1.0
                        temp_coords = np.clip(temp_coords, 0.005, 0.995)
                        temp_atom_indices = atomic_types[0].argmax(dim=-1).cpu().numpy()
                        temp_elements = [self.feature_extractor.elements[idx].symbol for idx in temp_atom_indices[:int(mask[0].sum().item())]]
                        if lattice_params is not None:
                            lm = lattice_params[0].cpu().detach().numpy().reshape(3, 3)
                            if np.linalg.norm(lm) < 1.0:
                                lm = np.eye(3) * (15.0 * len(temp_elements)) ** (1.0 / 3.0)
                            temp_lattice = Lattice(lm)
                        else:
                            side = (15.0 * len(temp_elements)) ** (1.0 / 3.0)
                            temp_lattice = Lattice.cubic(side)
                        temp_struct = Structure(temp_lattice, temp_elements, temp_coords[:len(temp_elements)], coords_are_cartesian=False)
                        
                        # Predict property
                        temp_features = self.feature_extractor.extract_all_features(temp_struct)
                        temp_atomic_types_t = torch.from_numpy(temp_features["atomic_types"]).unsqueeze(0).to(self.device)
                        temp_coordinates_t = torch.from_numpy(temp_features["coordinates"]).unsqueeze(0).to(self.device)
                        temp_mask_t = torch.from_numpy(temp_features["mask"]).unsqueeze(0).to(self.device)
                        temp_lattice_params_t = torch.from_numpy(temp_features["lattice_parameters"]).unsqueeze(0).to(self.device)
                        
                        temp_predictions = self.predictor(temp_atomic_types_t, temp_coordinates_t, temp_mask_t, temp_lattice_params_t)
                        pred_norm = temp_predictions[target_property].item()
                        predicted_value = self.inverse_transform_property(target_property, pred_norm)
                        
                        # Calculate error (both in raw space)
                        error = abs(predicted_value - target_value)
                        error_direction = predicted_value - target_value  # Positive if predicted > target
                        
                        if error < best_error:
                            best_error = error
                            best_coords = generated_coords.clone()
                        
                        # Adjust property condition: push toward target
                        # If predicted > target, we need to decrease property condition (move toward more negative)
                        # If predicted < target, we need to increase property condition (move toward more positive)
                        
                        # Correction factor based on error magnitude (much more aggressive)
                        if error > 3.0:
                            correction_factor = 2.5  # Very aggressive for large errors
                        elif error > 2.0:
                            correction_factor = 2.0  # Very aggressive
                        elif error > 1.5:
                            correction_factor = 1.5  # Aggressive
                        elif error > 1.0:
                            correction_factor = 1.2  # Strong
                        else:
                            correction_factor = 1.0  # Moderate-strong
                        
                        # Scale correction by refinement step (more aggressive increase)
                        step_multiplier = 1.0 + (refinement_step / max_refinement_steps) * 0.5
                        correction_factor *= step_multiplier
                        
                        # Calculate corrected target: move toward target
                        # If predicted is too high (positive error_direction), we need to push MORE negative
                        # If predicted is too low (negative error_direction), we need to push MORE positive
                        # Use the full error magnitude, not just direction
                        corrected_target = target_value - error_direction * error * correction_factor
                        
                        # Normalize the corrected target for conditioning (training-consistent)
                        corrected_normalized = self.normalize_property_training_consistent(target_property, corrected_target)
                        
                        # Use mostly corrected target, especially in later steps (much more aggressive)
                        correction_weight = min(0.8 + (refinement_step / max_refinement_steps) * 0.2, 1.0)
                        adjusted_normalized = (1 - correction_weight) * normalized_target + correction_weight * corrected_normalized
                        
                        # Clamp to reasonable range but allow more movement
                        adjusted_normalized = np.clip(adjusted_normalized, -4.0, 4.0)
                        
                        # Log refinement step for debugging
                        if refinement_step < 3 or error > 2.0:  # Log first few or large errors
                            print(f"  Refinement step {refinement_step}: predicted={predicted_value:.4f}, "
                                  f"target={target_value:.4f}, error={error:.4f}, "
                                  f"correction_factor={correction_factor:.3f}, "
                                  f"adjusted_norm={adjusted_normalized:.4f}")
                        
                        # Log to debug logger
                        if self.enable_logging:
                            self.logger.log_refinement_step(
                                step=refinement_step,
                                property_condition=corrected_target,
                                normalized_property_condition=adjusted_normalized,
                                predicted_property=predicted_value,
                                target_property=target_value,
                                error=error,
                                correction_factor=correction_factor,
                                guidance_scale=guidance_scale,
                                adaptive_guidance=adaptive_guidance,
                                num_diffusion_steps=fast_steps,
                                use_gradient_guidance=use_gradient_guidance,
                                gradient_guidance_weight=3.0 if use_gradient_guidance else 0.0
                            )
                        
                        if not (np.isnan(adjusted_normalized) or np.isinf(adjusted_normalized)):
                            if self.property_dim >= 2:
                                sign_bit = 1.0 if target_value < 0 else 0.0
                                property_condition = torch.tensor(
                                    [[adjusted_normalized, sign_bit]], device=self.device, dtype=torch.float32
                                ).expand(batch_size, -1)
                            else:
                                property_condition = torch.tensor(
                                    [[adjusted_normalized]], device=self.device, dtype=torch.float32
                                ).expand(batch_size, -1)
                            
                            # Dynamically increase guidance based on error
                            if error > 3.0:
                                adaptive_guidance = min(guidance_scale * 2.0, 50.0)
                            elif error > 2.5:
                                adaptive_guidance = min(guidance_scale * 1.5, 45.0)
                            elif error > 2.0:
                                adaptive_guidance = min(guidance_scale * 1.3, 40.0)
                            elif error > 1.5:
                                adaptive_guidance = min(guidance_scale * 1.2, 35.0)
                            elif error > 1.0:
                                adaptive_guidance = min(guidance_scale * 1.1, 32.0)
                            else:
                                adaptive_guidance = guidance_scale * 1.05
                    except Exception as e:
                        if refinement_step <= 2:
                            print(f"  Refinement step {refinement_step} failed: {e}")
                        adaptive_guidance = guidance_scale
                
                # Use 500 steps for all refinement iterations (good balance of speed/quality)
                # Final iteration gets full steps for best quality
                if refinement_step < max_refinement_steps - 1:
                    fast_steps = 500
                else:
                    fast_steps = num_steps if num_steps else 1000
                
                # Enable gradient guidance in the last few refinement steps
                use_gradient_guidance = refinement_step >= max(0, max_refinement_steps - 3)
                
                # Log refinement step to debug logger
                if self.enable_logging and refinement_step > 0:
                    try:
                        # Get current property prediction if available
                        current_pred = None
                        if generated_coords is not None:
                            try:
                                temp_coords = generated_coords[0].cpu().detach().numpy()
                                temp_coords = temp_coords - temp_coords.mean(axis=0) + 0.5
                                temp_coords = temp_coords % 1.0
                                temp_coords = np.clip(temp_coords, 0.005, 0.995)
                                temp_atom_indices = atomic_types[0].argmax(dim=-1).cpu().numpy()
                                temp_elements = [self.feature_extractor.elements[idx].symbol for idx in temp_atom_indices[:int(mask[0].sum().item())]]
                                _side = (15.0 * len(temp_elements)) ** (1.0 / 3.0)
                                temp_lattice = Lattice.cubic(_side)
                                temp_struct = Structure(temp_lattice, temp_elements, temp_coords[:len(temp_elements)], coords_are_cartesian=False)
                                temp_features = self.feature_extractor.extract_all_features(temp_struct)
                                temp_atomic_types_t = torch.from_numpy(temp_features["atomic_types"]).unsqueeze(0).to(self.device)
                                temp_coordinates_t = torch.from_numpy(temp_features["coordinates"]).unsqueeze(0).to(self.device)
                                temp_mask_t = torch.from_numpy(temp_features["mask"]).unsqueeze(0).to(self.device)
                                temp_lattice_params_t = torch.from_numpy(temp_features["lattice_parameters"]).unsqueeze(0).to(self.device)
                                temp_predictions = self.predictor(temp_atomic_types_t, temp_coordinates_t, temp_mask_t, temp_lattice_params_t)
                                current_pred = self.inverse_transform_property(target_property, temp_predictions[target_property].item())
                            except:
                                pass
                        
                        self.logger.log_refinement_step(
                            step=refinement_step,
                            property_condition=target_value,
                            normalized_property_condition=normalized_target if refinement_step == 0 else adjusted_normalized if 'adjusted_normalized' in locals() else normalized_target,
                            predicted_property=current_pred,
                            target_property=target_value,
                            error=abs(current_pred - target_value) if current_pred is not None else None,
                            correction_factor=correction_factor if refinement_step > 0 else None,
                            guidance_scale=guidance_scale,
                            adaptive_guidance=adaptive_guidance,
                            num_diffusion_steps=fast_steps,
                            use_gradient_guidance=use_gradient_guidance,
                            gradient_guidance_weight=3.0 if use_gradient_guidance else 0.0
                        )
                    except:
                        pass  # Don't fail generation if logging fails
                
                gradient_weight = 10.0 if (use_gradient_guidance and target_value < 0) else (5.0 if use_gradient_guidance else 0.0)
                
                # For refinement steps > 0, re-noise the best result and denoise
                # from a partial timestep instead of starting from pure noise
                use_init = (refinement_step > 0 and best_coords is not None)
                refine_fraction = 0.5 if use_init else 1.0
                
                current_coords = self.diffusion.sample(
                    self.diffusion_model,
                    (batch_size, num_atoms),
                    atomic_types,
                    mask,
                    property_condition,
                    lattice_params,
                    num_steps=fast_steps,
                    guidance_scale=adaptive_guidance,
                    predictor_model=self.predictor if use_gradient_guidance else None,
                    target_property=target_property,
                    target_value=target_value,
                    target_value_normalized=normalized_target,
                    predictor_guidance_weight=gradient_weight,
                    init_xt=best_coords if use_init else None,
                    start_step_fraction=refine_fraction
                )
                
                # Check for NaN/Inf in generated coordinates
                if torch.isnan(current_coords).any() or torch.isinf(current_coords).any():
                    if refinement_step == 0:
                        print(f"  WARNING: Generated coordinates contain NaN/Inf.")
                    # Replace NaN/Inf with small random values
                    current_coords = torch.where(
                        torch.isnan(current_coords) | torch.isinf(current_coords),
                        torch.randn_like(current_coords) * 0.1,
                        current_coords
                    )
                
                # Keep best generation (closest to target)
                if use_iterative_refinement and refinement_step < max_refinement_steps - 1:
                    # Use best coords if available, otherwise use current
                    if best_coords is not None:
                        generated_coords = best_coords
                    elif generated_coords is None or not torch.isnan(current_coords).any():
                        generated_coords = current_coords
                else:
                    # Use best if available, otherwise use current
                    generated_coords = best_coords if best_coords is not None else current_coords
                    break
        
        # Final check for NaN/Inf
        if torch.isnan(generated_coords).any() or torch.isinf(generated_coords).any():
            print(f"  WARNING: Final coordinates still contain NaN/Inf. Replacing with zeros.")
            generated_coords = torch.where(
                torch.isnan(generated_coords) | torch.isinf(generated_coords),
                torch.zeros_like(generated_coords),
                generated_coords
            )
        
        # Convert to structures
        coord_stats = generated_coords.cpu().detach()
        print(f"  Coord stats: min={coord_stats.min().item():.4f}, max={coord_stats.max().item():.4f}, "
              f"mean={coord_stats.mean().item():.4f}, std={coord_stats.std().item():.4f}, "
              f"nan={torch.isnan(coord_stats).sum().item()}, inf={torch.isinf(coord_stats).sum().item()}")
        structures = []
        for i in range(batch_size):
            try:
                # Get atomic types for this sample
                atom_indices = atomic_types[i].argmax(dim=-1).cpu().detach().numpy()
                element_symbols = [
                    self.feature_extractor.elements[idx].symbol
                    for idx in atom_indices[:int(mask[i].sum().item())]
                ]
                
                # Get coordinates (detach to remove gradient tracking)
                coords = generated_coords[i].cpu().detach().numpy()
                coords = coords[:len(element_symbols)]
                
                if np.any(np.isnan(coords)) or np.any(np.isinf(coords)):
                    print(f"  Structure {i}: Invalid coordinates (NaN/Inf), skipping")
                    continue
                
                # Recenter structure at (0.5, 0.5, 0.5) then wrap periodically
                coords = coords - coords.mean(axis=0) + 0.5
                coords = coords % 1.0
                coords = np.clip(coords, 0.005, 0.995)
                
                if np.any(np.isnan(coords)) or np.any(np.isinf(coords)):
                    print(f"  Structure {i}: Coordinates became NaN/Inf after normalization, skipping")
                    continue
                
                # Create lattice from sampled training parameters or reasonable default
                if lattice_params is not None:
                    lattice_matrix = lattice_params[i].cpu().detach().numpy().reshape(3, 3)
                    if np.linalg.norm(lattice_matrix) < 1.0:
                        # Fallback: scale based on number of atoms
                        vol_per_atom = 15.0  # ~15 A^3 per atom is typical
                        target_vol = vol_per_atom * len(element_symbols)
                        side = target_vol ** (1.0 / 3.0)
                        lattice_matrix = np.eye(3) * side
                    lattice = Lattice(lattice_matrix)
                else:
                    vol_per_atom = 15.0
                    target_vol = vol_per_atom * len(element_symbols)
                    side = target_vol ** (1.0 / 3.0)
                    lattice = Lattice.cubic(side)
                
                # Pairwise repulsion to resolve close contacts in fractional space
                n_valid = len(coords)
                for _rep in range(10):
                    moved = False
                    for a in range(n_valid):
                        for b in range(a + 1, n_valid):
                            diff = coords[a] - coords[b]
                            diff = diff - np.round(diff)  # minimum image convention
                            d = np.linalg.norm(diff)
                            if d < 0.08:
                                push = diff / (d + 1e-8) * 0.04
                                coords[a] = (coords[a] + push) % 1.0
                                coords[b] = (coords[b] - push) % 1.0
                                moved = True
                    if not moved:
                        break
                coords = np.clip(coords, 0.005, 0.995)
                
                structure = Structure(lattice, element_symbols, coords, coords_are_cartesian=False)
                structures.append(structure)
            except Exception as e:
                print(f"Error creating structure {i}: {e}")
                continue
        
        # End logging if enabled
        if self.enable_logging and structures:
            # Predict final property for logging
            try:
                final_struct = structures[0]
                final_features = self.feature_extractor.extract_all_features(final_struct)
                final_atomic_types_t = torch.from_numpy(final_features["atomic_types"]).unsqueeze(0).to(self.device)
                final_coordinates_t = torch.from_numpy(final_features["coordinates"]).unsqueeze(0).to(self.device)
                final_mask_t = torch.from_numpy(final_features["mask"]).unsqueeze(0).to(self.device)
                final_lattice_params_t = torch.from_numpy(final_features["lattice_parameters"]).unsqueeze(0).to(self.device)
                final_predictions = self.predictor(final_atomic_types_t, final_coordinates_t, final_mask_t, final_lattice_params_t)
                final_predicted = self.inverse_transform_property(target_property, final_predictions[target_property].item())
                final_error = abs(final_predicted - target_value)
            except:
                final_predicted = None
                final_error = None
            
            self.logger.end_generation(
                final_predicted_property=final_predicted,
                final_error=final_error,
                success=len(structures) > 0
            )
        
        return structures
    
    def filter_by_property(self,
                          structures: List[Structure],
                          target_property: str,
                          target_value: float,
                          threshold: float = 0.2) -> List[Tuple[Structure, float]]:
        """
        Filter structures by predicted property.
        
        Args:
            structures: List of structures.
            target_property: Property name.
            target_value: Target value.
            threshold: Maximum deviation from target.
            
        Returns:
            List of (structure, predicted_value) tuples.
        """
        filtered = []
        
        for struct in tqdm(structures, desc="Filtering by property"):
            try:
                # Extract features
                features = self.feature_extractor.extract_all_features(struct)
                
                # Convert to tensors
                atomic_types = torch.from_numpy(features["atomic_types"]).unsqueeze(0).to(self.device)
                coordinates = torch.from_numpy(features["coordinates"]).unsqueeze(0).to(self.device)
                mask = torch.from_numpy(features["mask"]).unsqueeze(0).to(self.device)
                lattice_params = torch.from_numpy(features["lattice_parameters"]).unsqueeze(0).to(self.device)
                
                # Predict property
                predictions = self.predictor(atomic_types, coordinates, mask, lattice_params)
                
                if target_property in predictions:
                    pred_raw = self.inverse_transform_property(target_property, predictions[target_property].item())
                    if abs(pred_raw - target_value) <= threshold:
                        filtered.append((struct, pred_raw))
            except Exception as e:
                print(f"Error predicting property: {e}")
                continue
        
        return filtered
    
    def generate_candidates(self,
                           num_candidates: int,
                           target_property: str,
                           target_value: float,
                           num_atoms_range: Tuple[int, int] = (4, 20),
                           allowed_elements: Optional[List[str]] = None,
                           batch_size: int = 32,
                           guidance_scale: float = 30.0,
                           max_refinement_steps: int = 10) -> List[Dict]:
        """
        Generate candidate structures.
        
        Args:
            num_candidates: Number of candidates to generate.
            target_property: Property to target.
            target_value: Target property value.
            num_atoms_range: Range of atom counts.
            allowed_elements: Allowed chemical elements.
            batch_size: Batch size for generation.
            
        Returns:
            List of candidate dictionaries with structures and properties.
        """
        # Generate more candidates than needed, then filter to best ones
        generation_multiplier = 5  # Generate 5x candidates, filter to best
        num_to_generate = num_candidates * generation_multiplier
        print(f"Generating {num_to_generate} candidates (will filter to top {num_candidates})...")
        
        all_candidates = []
        
        # Generate in batches
        num_batches = (num_to_generate + batch_size - 1) // batch_size
        
        from tqdm import tqdm
        for batch_idx in tqdm(range(num_batches), desc="Generating batches"):
            if len(all_candidates) >= num_to_generate:
                break
                
            current_batch_size = min(batch_size, num_to_generate - len(all_candidates))
            
            # Sample number of atoms for each structure in batch
            num_atoms_list = np.random.randint(
                num_atoms_range[0], num_atoms_range[1] + 1, current_batch_size
            )
            
            # Create atomic types and masks
            max_atoms = max(num_atoms_list)
            atomic_types = torch.zeros(
                current_batch_size, max_atoms, self.feature_extractor.num_elements,
                device=self.device
            )
            mask = torch.zeros(current_batch_size, max_atoms, device=self.device)
            
            for i, num_atoms in enumerate(num_atoms_list):
                element_indices = self.sample_elements_for_target(
                    target_property, target_value, num_atoms
                )
                for j, elem_idx in enumerate(element_indices):
                    atomic_types[i, j, elem_idx] = 1.0
                mask[i, :num_atoms] = 1.0
            
            # Sample lattice parameters from training data
            lattice_params_batch = []
            for i in range(current_batch_size):
                lp = self.sample_lattice_for_target(target_property, target_value)
                if lp is not None:
                    lattice_params_batch.append(lp)
                else:
                    lattice_params_batch.append(np.eye(3).flatten() * 0)  # will trigger default
            lattice_params_tensor = torch.tensor(
                np.array(lattice_params_batch), device=self.device, dtype=torch.float32
            )
            has_valid_lattice = lattice_params_tensor.abs().sum() > 0
            
            print(f"  Batch {batch_idx + 1}/{num_batches}: Generating {current_batch_size} structures...")
            structures = self.generate_with_guidance(
                atomic_types, mask, target_property, target_value,
                num_samples=current_batch_size,
                guidance_scale=guidance_scale,
                use_iterative_refinement=True,
                max_refinement_steps=max_refinement_steps,
                lattice_params=lattice_params_tensor if has_valid_lattice else None
            )
            print(f"  Batch {batch_idx + 1}: Generated {len(structures)} valid structures")
            
            n_rejected = {}
            for struct in structures:
                if struct is None:
                    continue
                is_valid, error_msg = self.constraints.validate_structure(struct)
                if not is_valid:
                    n_rejected[error_msg] = n_rejected.get(error_msg, 0) + 1
                    continue
                
                try:
                    features = self.feature_extractor.extract_all_features(struct)
                    atomic_types_t = torch.from_numpy(features["atomic_types"]).unsqueeze(0).to(self.device)
                    coordinates_t = torch.from_numpy(features["coordinates"]).unsqueeze(0).to(self.device)
                    mask_t = torch.from_numpy(features["mask"]).unsqueeze(0).to(self.device)
                    lattice_params_t = torch.from_numpy(features["lattice_parameters"]).unsqueeze(0).to(self.device)
                    
                    predictions = self.predictor(atomic_types_t, coordinates_t, mask_t, lattice_params_t)
                    raw_predictions = {}
                    for k, v in predictions.items():
                        raw_predictions[k] = self.inverse_transform_property(k, v.item()) if self._scaler_key(k) else v.item()
                    candidate = {
                        "structure": struct,
                        "predictions": raw_predictions,
                        "num_atoms": len(struct),
                        "formula": struct.formula
                    }
                    all_candidates.append(candidate)
                except Exception as e:
                    continue
            if n_rejected:
                print(f"  Batch {batch_idx + 1} rejections: {n_rejected}")
        
        # Sort by property value (closest to target)
        all_candidates.sort(
            key=lambda x: abs(x["predictions"].get(target_property, float("inf")) - target_value)
        )
        
        # Return top candidates closest to target
        return all_candidates[:num_candidates]  

def main():
    parser = argparse.ArgumentParser(description="Generate candidate crystal structures")
    parser.add_argument("--predictor-checkpoint", type=str, required=True,
                       help="Path to predictor checkpoint")
    parser.add_argument("--diffusion-checkpoint", type=str, required=True,
                       help="Path to diffusion checkpoint")
    parser.add_argument("--target-property", type=str, default="formation_energy",
                       choices=["formation_energy", "band_gap"],
                       help="Target property")
    parser.add_argument("--target-value", type=float, required=True,
                       help="Target property value")
    parser.add_argument("--num-candidates", type=int, default=1000,
                       help="Number of candidates to generate")
    parser.add_argument("--output-dir", type=str, default="results/generated",
                       help="Output directory")
    parser.add_argument("--device", type=str, default=None,
                       help="Device: cuda | dml | cpu. Auto: cuda > dml (Qualcomm/AMD/Intel) > cpu. Use dml for Adreno GPU.")
    parser.add_argument("--guidance-scale", type=float, default=30.0,
                       help="Classifier-free guidance scale (higher = stronger property conditioning, default 30)")
    parser.add_argument("--max-refinement-steps", type=int, default=10,
                       help="Max iterative refinement steps (default 10)")
    parser.add_argument("--batch-size", type=int, default=32,
                       help="Batch size per generation step (default 32; use 4 or 8 for GPU stability on DirectML)")
    
    args = parser.parse_args()
    
    # Device: cuda > dml (Adreno/AMD/Intel on Windows) > cpu. Use --device dml for Qualcomm GPU.
    device = get_device_from_args(args.device)
    print(f"Using device: {device}")
    
    # Load models
    print("Loading models...")
    
    # Predictor
    predictor_checkpoint = torch.load(args.predictor_checkpoint, map_location="cpu")
    predictor_config = predictor_checkpoint["config"]["model"]
    predictor = TransformerPredictor(**predictor_config).to(device)
    predictor.load_state_dict(predictor_checkpoint["model_state_dict"])
    predictor.eval()
    
    # Diffusion
    diffusion_checkpoint = torch.load(args.diffusion_checkpoint, map_location="cpu")
    diffusion_config = diffusion_checkpoint["config"]
    
    noise_schedule = NoiseSchedule(**diffusion_config["noise_schedule"])
    diffusion_process = DiffusionProcess(noise_schedule)
    
    diffusion_model = E3DenoisingNetwork(**diffusion_config["model"]).to(device)
    # Load state dict with strict=False to handle architecture changes (e.g., removed LayerNorm)
    diffusion_model.load_state_dict(diffusion_checkpoint["model_state_dict"], strict=False)
    diffusion_model.eval()
    
    # Constraints and feature extractor
    constraints = ChemicalSpaceConstraints(max_atoms=20)
    feature_extractor = FeatureExtractor(max_atoms=20)
    
    # Load scaler info for property normalization
    scaler_info = None
    scaler_path = Path("data/processed/scaler_info.json")
    if scaler_path.exists():
        with open(scaler_path, "r") as f:
            scaler_info = json.load(f)
        print(f"Loaded scaler info from {scaler_path}")
    else:
        print("Warning: scaler_info.json not found. Property values will not be normalized.")
    
    # Generator (pass property_dim so sign-conditioned models get [normalized, sign_bit])
    diffusion_model_property_dim = diffusion_config.get("model", {}).get("property_dim", 1)
    generator = PropertyGuidedGenerator(
        predictor, diffusion_model, diffusion_process,
        constraints, feature_extractor, device, scaler_info,
        diffusion_model_property_dim=diffusion_model_property_dim
    )
    
    # Generate candidates
    print(f"\nGenerating candidates with target {args.target_property} = {args.target_value} "
          f"(guidance_scale={args.guidance_scale}, max_refinement_steps={args.max_refinement_steps})...")
    candidates = generator.generate_candidates(
        num_candidates=args.num_candidates,
        target_property=args.target_property,
        target_value=args.target_value,
        batch_size=args.batch_size,
        guidance_scale=args.guidance_scale,
        max_refinement_steps=args.max_refinement_steps
    )
    
    print(f"Generated {len(candidates)} valid candidates")
    
    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save structures as CIF files
    cif_dir = output_dir / "cif_files"
    cif_dir.mkdir(exist_ok=True)
    
    metadata = []
    for i, candidate in enumerate(candidates):
        cif_path = cif_dir / f"candidate_{i:06d}.cif"
        candidate["structure"].to(fmt="cif", filename=str(cif_path))
        
        metadata.append({
            "candidate_id": i,
            "cif_file": str(cif_path.relative_to(output_dir)),
            "formula": candidate["formula"],
            "num_atoms": candidate["num_atoms"],
            "predictions": candidate["predictions"],
            "target_property": args.target_property,
            "target_value": args.target_value,
            "error": abs(candidate["predictions"].get(args.target_property, 0) - args.target_value)
        })
    
    # Save metadata
    metadata_path = output_dir / "candidates_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\nResults saved to {output_dir}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
