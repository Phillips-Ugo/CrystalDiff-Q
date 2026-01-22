"""
Property-guided generation script combining predictor and diffusion model.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import numpy as np
from pymatgen.core import Structure, Lattice
from tqdm import tqdm

from models.predictor.transformer_predictor import TransformerPredictor
from models.diffusion.diffusion_model import DiffusionProcess, NoiseSchedule
from models.diffusion.e3_network import E3DenoisingNetwork
from scripts.constraints import ChemicalSpaceConstraints
from scripts.preprocessing.feature_extraction import FeatureExtractor


class PropertyGuidedGenerator:
    """Property-guided crystal structure generator."""
    
    def __init__(self,
                 predictor_model: TransformerPredictor,
                 diffusion_model: E3DenoisingNetwork,
                 diffusion_process: DiffusionProcess,
                 constraints: ChemicalSpaceConstraints,
                 feature_extractor: FeatureExtractor,
                 device: torch.device):
        """
        Initialize generator.
        
        Args:
            predictor_model: Trained property predictor.
            diffusion_model: Trained diffusion model.
            diffusion_process: Diffusion process object.
            constraints: Chemical space constraints.
            feature_extractor: Feature extractor for property prediction.
            device: Device to run on.
        """
        self.predictor = predictor_model.to(device)
        self.predictor.eval()
        
        self.diffusion_model = diffusion_model.to(device)
        self.diffusion_model.eval()
        
        self.diffusion = diffusion_process
        self.constraints = constraints
        self.feature_extractor = feature_extractor
        self.device = device
    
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
    
    def generate_with_guidance(self,
                              atomic_types: torch.Tensor,
                              mask: torch.Tensor,
                              target_property: str,
                              target_value: float,
                              num_samples: int = 1,
                              guidance_strength: float = 1.0,
                              num_steps: Optional[int] = None,
                              lattice_params: Optional[torch.Tensor] = None) -> List[Structure]:
        """
        Generate structures with property guidance.
        
        Args:
            atomic_types: Atomic types, shape (batch, num_atoms, num_elements).
            mask: Validity mask, shape (batch, num_atoms).
            target_property: Property to target ('formation_energy' or 'band_gap').
            target_value: Target property value.
            num_samples: Number of samples to generate.
            guidance_strength: Strength of property guidance.
            num_steps: Number of diffusion steps. If None, use all steps.
            lattice_params: Optional lattice parameters.
            
        Returns:
            List of generated Structure objects.
        """
        batch_size = atomic_types.size(0)
        num_atoms = atomic_types.size(1)
        
        # Prepare property condition
        property_condition = torch.tensor(
            [[target_value]], device=self.device
        ).expand(batch_size, -1)
        
        # Generate structures using diffusion
        generated_coords = self.diffusion.sample(
            self.diffusion_model,
            (batch_size, num_atoms),
            atomic_types,
            mask,
            property_condition,
            lattice_params,
            num_steps=num_steps
        )
        
        # Convert to structures
        structures = []
        for i in range(batch_size):
            try:
                # Get atomic types for this sample
                atom_indices = atomic_types[i].argmax(dim=-1).cpu().numpy()
                element_symbols = [
                    self.feature_extractor.elements[idx].symbol
                    for idx in atom_indices[:int(mask[i].sum().item())]
                ]
                
                # Get coordinates
                coords = generated_coords[i].cpu().numpy()
                coords = coords[:len(element_symbols)]
                
                # Create lattice (use identity if not provided)
                if lattice_params is not None:
                    lattice_matrix = lattice_params[i].cpu().numpy().reshape(3, 3)
                    lattice = Lattice(lattice_matrix)
                else:
                    # Default cubic lattice
                    lattice = Lattice.cubic(10.0)
                
                # Create structure
                structure = Structure(lattice, element_symbols, coords)
                structures.append(structure)
            except Exception as e:
                print(f"Error creating structure {i}: {e}")
                continue
        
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
                    pred_value = predictions[target_property].item()
                    
                    # Check if within threshold
                    if abs(pred_value - target_value) <= threshold:
                        filtered.append((struct, pred_value))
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
                           batch_size: int = 32) -> List[Dict]:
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
        print(f"Generating {num_candidates} candidates...")
        
        all_candidates = []
        
        # Generate in batches
        num_batches = (num_candidates + batch_size - 1) // batch_size
        
        for batch_idx in range(num_batches):
            current_batch_size = min(batch_size, num_candidates - len(all_candidates))
            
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
                # Sample random atomic types (simplified - in practice, use learned distribution)
                for j in range(num_atoms):
                    # Random element
                    elem_idx = np.random.randint(0, self.feature_extractor.num_elements)
                    atomic_types[i, j, elem_idx] = 1.0
                mask[i, :num_atoms] = 1.0
            
            # Generate structures
            structures = self.generate_with_guidance(
                atomic_types, mask, target_property, target_value, num_samples=current_batch_size
            )
            
            # Validate and filter
            for struct in structures:
                if struct is None:
                    continue
                
                # Check constraints
                is_valid, error_msg = self.constraints.validate_structure(struct)
                if not is_valid:
                    continue
                
                # Predict properties
                try:
                    features = self.feature_extractor.extract_all_features(struct)
                    atomic_types_t = torch.from_numpy(features["atomic_types"]).unsqueeze(0).to(self.device)
                    coordinates_t = torch.from_numpy(features["coordinates"]).unsqueeze(0).to(self.device)
                    mask_t = torch.from_numpy(features["mask"]).unsqueeze(0).to(self.device)
                    lattice_params_t = torch.from_numpy(features["lattice_parameters"]).unsqueeze(0).to(self.device)
                    
                    predictions = self.predictor(atomic_types_t, coordinates_t, mask_t, lattice_params_t)
                    
                    candidate = {
                        "structure": struct,
                        "predictions": {k: v.item() for k, v in predictions.items()},
                        "num_atoms": len(struct),
                        "formula": struct.formula
                    }
                    all_candidates.append(candidate)
                except Exception as e:
                    print(f"Error processing candidate: {e}")
                    continue
            
            if len(all_candidates) >= num_candidates:
                break
        
        # Sort by property value (closest to target)
        all_candidates.sort(
            key=lambda x: abs(x["predictions"].get(target_property, float("inf")) - target_value)
        )
        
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
                       help="Device to use")
    
    args = parser.parse_args()
    
    # Device
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load models
    print("Loading models...")
    
    # Predictor
    predictor_checkpoint = torch.load(args.predictor_checkpoint, map_location=device)
    predictor_config = predictor_checkpoint["config"]["model"]
    predictor = TransformerPredictor(**predictor_config).to(device)
    predictor.load_state_dict(predictor_checkpoint["model_state_dict"])
    predictor.eval()
    
    # Diffusion
    diffusion_checkpoint = torch.load(args.diffusion_checkpoint, map_location=device)
    diffusion_config = diffusion_checkpoint["config"]
    
    noise_schedule = NoiseSchedule(**diffusion_config["noise_schedule"])
    diffusion_process = DiffusionProcess(noise_schedule)
    
    diffusion_model = E3DenoisingNetwork(**diffusion_config["model"]).to(device)
    diffusion_model.load_state_dict(diffusion_checkpoint["model_state_dict"])
    diffusion_model.eval()
    
    # Constraints and feature extractor
    constraints = ChemicalSpaceConstraints(max_atoms=20)
    feature_extractor = FeatureExtractor(max_atoms=20)
    
    # Generator
    generator = PropertyGuidedGenerator(
        predictor, diffusion_model, diffusion_process,
        constraints, feature_extractor, device
    )
    
    # Generate candidates
    print(f"\nGenerating candidates with target {args.target_property} = {args.target_value}...")
    candidates = generator.generate_candidates(
        num_candidates=args.num_candidates,
        target_property=args.target_property,
        target_value=args.target_value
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
