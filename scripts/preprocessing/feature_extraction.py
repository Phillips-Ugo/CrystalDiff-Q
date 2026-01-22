"""
Feature extraction from crystal structures.

Extracts atomic types, fractional coordinates, lattice parameters,
and chemical composition vectors for model training.
"""

import json
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from pymatgen.core import Structure
from pymatgen.core.periodic_table import Element
from tqdm import tqdm
import h5py


class FeatureExtractor:
    """Extract features from crystal structures."""
    
    def __init__(self, max_atoms: int = 20):
        """
        Initialize feature extractor.
        
        Args:
            max_atoms: Maximum atoms per unit cell (for padding).
        """
        self.max_atoms = max_atoms
        
        # Get all elements (up to atomic number 118)
        self.elements = [Element.from_Z(i) for i in range(1, 119)]
        self.element_to_idx = {el.symbol: idx for idx, el in enumerate(self.elements)}
        self.num_elements = len(self.elements)
    
    def extract_atomic_types(self, structure: Structure) -> np.ndarray:
        """
        Extract atomic types as one-hot encodings.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Array of shape (max_atoms, num_elements) with one-hot encodings.
        """
        atomic_types = np.zeros((self.max_atoms, self.num_elements), dtype=np.float32)
        
        for i, site in enumerate(structure[:self.max_atoms]):
            element_symbol = site.specie.symbol
            if element_symbol in self.element_to_idx:
                atomic_types[i, self.element_to_idx[element_symbol]] = 1.0
        
        return atomic_types
    
    def extract_coordinates(self, structure: Structure) -> np.ndarray:
        """
        Extract fractional coordinates.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Array of shape (max_atoms, 3) with fractional coordinates.
        """
        coords = np.zeros((self.max_atoms, 3), dtype=np.float32)
        
        for i, site in enumerate(structure[:self.max_atoms]):
            coords[i] = site.frac_coords
        
        return coords
    
    def extract_lattice_parameters(self, structure: Structure) -> np.ndarray:
        """
        Extract lattice parameters.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Array of shape (9,) with lattice matrix flattened.
        """
        lattice_matrix = structure.lattice.matrix
        return lattice_matrix.flatten().astype(np.float32)
    
    def extract_composition_vector(self, structure: Structure) -> np.ndarray:
        """
        Extract chemical composition as a vector.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Array of shape (num_elements,) with element counts normalized.
        """
        comp_vector = np.zeros(self.num_elements, dtype=np.float32)
        composition = structure.composition
        
        total_atoms = sum(composition.values())
        if total_atoms > 0:
            for element, count in composition.items():
                if element.symbol in self.element_to_idx:
                    comp_vector[self.element_to_idx[element.symbol]] = count / total_atoms
        
        return comp_vector
    
    def extract_mask(self, structure: Structure) -> np.ndarray:
        """
        Extract mask indicating which atom positions are valid.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Array of shape (max_atoms,) with 1 for valid positions, 0 otherwise.
        """
        mask = np.zeros(self.max_atoms, dtype=np.float32)
        num_atoms = min(len(structure), self.max_atoms)
        mask[:num_atoms] = 1.0
        return mask
    
    def extract_all_features(self, structure: Structure) -> Dict[str, np.ndarray]:
        """
        Extract all features from a structure.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Dictionary with feature arrays.
        """
        features = {
            "atomic_types": self.extract_atomic_types(structure),
            "coordinates": self.extract_coordinates(structure),
            "lattice_parameters": self.extract_lattice_parameters(structure),
            "composition_vector": self.extract_composition_vector(structure),
            "mask": self.extract_mask(structure),
            "num_atoms": np.array([len(structure)], dtype=np.int32)
        }
        
        return features
    
    def extract_from_metadata(self, 
                             metadata_list: List[Dict],
                             base_dir: Path,
                             split_name: str) -> Tuple[List[Dict], List[Dict]]:
        """
        Extract features from all structures in metadata.
        
        Args:
            metadata_list: List of metadata dictionaries.
            base_dir: Base directory for CIF files.
            split_name: Name of data split (train/val/test).
            
        Returns:
            Tuple of (feature_dicts, updated_metadata_list).
        """
        print(f"Extracting features from {len(metadata_list)} structures ({split_name})...")
        
        feature_dicts = []
        updated_metadata = []
        
        for meta in tqdm(metadata_list, desc=f"Extracting {split_name}"):
            try:
                # Load structure
                cif_path = base_dir / meta["cif_file"]
                if not cif_path.exists():
                    continue
                
                structure = Structure.from_file(str(cif_path))
                
                # Extract features
                features = self.extract_all_features(structure)
                
                # Add property values if available
                if "formation_energy_per_atom" in meta:
                    features["formation_energy"] = np.array(
                        [meta["formation_energy_per_atom"]], dtype=np.float32
                    )
                if "formation_energy_per_atom_normalized" in meta:
                    features["formation_energy_normalized"] = np.array(
                        [meta["formation_energy_per_atom_normalized"]], dtype=np.float32
                    )
                
                if "band_gap" in meta:
                    features["band_gap"] = np.array(
                        [meta["band_gap"]], dtype=np.float32
                    )
                if "band_gap_normalized" in meta:
                    features["band_gap_normalized"] = np.array(
                        [meta["band_gap_normalized"]], dtype=np.float32
                    )
                
                feature_dicts.append(features)
                updated_metadata.append(meta)
                
            except Exception as e:
                print(f"Error extracting features from {meta.get('material_id', 'unknown')}: {e}")
                continue
        
        print(f"Successfully extracted features from {len(feature_dicts)} structures.")
        return feature_dicts, updated_metadata
    
    def save_features_hdf5(self, 
                          feature_dicts: List[Dict],
                          output_path: Path):
        """
        Save features to HDF5 file.
        
        Args:
            feature_dicts: List of feature dictionaries.
            output_path: Path to output HDF5 file.
        """
        print(f"Saving features to {output_path}...")
        
        with h5py.File(output_path, "w") as f:
            # Create datasets for each feature type
            num_samples = len(feature_dicts)
            
            # Initialize datasets
            datasets = {}
            for key, value in feature_dicts[0].items():
                shape = (num_samples,) + value.shape
                datasets[key] = f.create_dataset(
                    key, shape=shape, dtype=value.dtype
                )
            
            # Fill datasets
            for i, features in enumerate(tqdm(feature_dicts, desc="Writing to HDF5")):
                for key, value in features.items():
                    datasets[key][i] = value
        
        print(f"Saved {num_samples} samples to {output_path}")
    
    def save_features_pytorch(self, 
                             feature_dicts: List[Dict],
                             output_path: Path):
        """
        Save features as PyTorch tensors.
        
        Args:
            feature_dicts: List of feature dictionaries.
            output_path: Path to output .pt file.
        """
        print(f"Saving features to {output_path}...")
        
        # Convert to tensors
        tensor_dict = {}
        for key in feature_dicts[0].keys():
            arrays = [features[key] for features in feature_dicts]
            tensor_dict[key] = torch.from_numpy(np.stack(arrays))
        
        torch.save(tensor_dict, output_path)
        print(f"Saved {len(feature_dicts)} samples to {output_path}")


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Extract features from crystal structures")
    parser.add_argument("--metadata-dir", type=str, default="data/processed",
                       help="Directory containing metadata JSON files")
    parser.add_argument("--output-dir", type=str, default="data/processed",
                       help="Output directory for features")
    parser.add_argument("--format", type=str, choices=["hdf5", "pytorch"], default="pytorch",
                       help="Output format")
    parser.add_argument("--max-atoms", type=int, default=20,
                       help="Maximum atoms per unit cell")
    
    args = parser.parse_args()
    
    metadata_dir = Path(args.metadata_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    extractor = FeatureExtractor(max_atoms=args.max_atoms)
    
    # Process each split
    for split_name in ["train", "val", "test"]:
        metadata_path = metadata_dir / f"{split_name}_metadata.json"
        
        if not metadata_path.exists():
            print(f"Warning: {metadata_path} does not exist, skipping...")
            continue
        
        with open(metadata_path, "r") as f:
            metadata_list = json.load(f)
        
        # Extract features
        feature_dicts, updated_metadata = extractor.extract_from_metadata(
            metadata_list, metadata_dir, split_name
        )
        
        # Save features
        if args.format == "hdf5":
            output_path = output_dir / f"{split_name}_features.h5"
            extractor.save_features_hdf5(feature_dicts, output_path)
        else:
            output_path = output_dir / f"{split_name}_features.pt"
            extractor.save_features_pytorch(feature_dicts, output_path)
        
        # Save updated metadata
        updated_metadata_path = output_dir / f"{split_name}_metadata.json"
        with open(updated_metadata_path, "w") as f:
            json.dump(updated_metadata, f, indent=2)


if __name__ == "__main__":
    main()
