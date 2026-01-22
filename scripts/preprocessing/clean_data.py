"""
Data cleaning and preprocessing pipeline.

Removes duplicates, validates structural completeness, filters by constraints,
and normalizes properties.
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")


class DataCleaner:
    """Clean and preprocess crystal structure data."""
    
    def __init__(self, 
                 max_atoms: int = 20,
                 train_split: float = 0.8,
                 val_split: float = 0.1,
                 test_split: float = 0.1):
        """
        Initialize the data cleaner.
        
        Args:
            max_atoms: Maximum atoms per unit cell.
            train_split: Fraction for training set.
            val_split: Fraction for validation set.
            test_split: Fraction for test set.
        """
        assert abs(train_split + val_split + test_split - 1.0) < 1e-6, \
            "Splits must sum to 1.0"
        
        self.max_atoms = max_atoms
        self.train_split = train_split
        self.val_split = val_split
        self.test_split = test_split
        
        self.structure_matcher = StructureMatcher()
        
    def load_metadata(self, metadata_paths: List[Path]) -> List[Dict]:
        """Load metadata from JSON files."""
        all_metadata = []
        
        for path in metadata_paths:
            if not path.exists():
                print(f"Warning: {path} does not exist, skipping...")
                continue
            
            with open(path, "r") as f:
                metadata = json.load(f)
                if isinstance(metadata, list):
                    all_metadata.extend(metadata)
                else:
                    all_metadata.append(metadata)
        
        print(f"Loaded {len(all_metadata)} total entries from metadata files.")
        return all_metadata
    
    def load_structure(self, metadata_entry: Dict, base_dir: Path) -> Optional[Structure]:
        """Load structure from CIF file."""
        try:
            cif_path = base_dir / metadata_entry["cif_file"]
            if not cif_path.exists():
                return None
            
            structure = Structure.from_file(str(cif_path))
            return structure
        except Exception as e:
            print(f"Error loading structure {metadata_entry.get('material_id', 'unknown')}: {e}")
            return None
    
    def validate_structure(self, structure: Structure, metadata: Dict) -> bool:
        """
        Validate structural completeness.
        
        Args:
            structure: Pymatgen Structure object.
            metadata: Metadata dictionary.
            
        Returns:
            True if structure is valid.
        """
        # Check atom count
        if len(structure) > self.max_atoms:
            return False
        
        # Check for valid lattice
        if structure.lattice is None:
            return False
        
        # Check for valid atomic positions
        if len(structure.sites) == 0:
            return False
        
        # Check for valid species
        for site in structure:
            if site.specie is None:
                return False
        
        # Check for reasonable lattice parameters
        lengths = structure.lattice.abc
        angles = structure.lattice.angles
        
        # Lattice lengths should be positive and reasonable (0.5 - 100 Angstrom)
        if any(l <= 0 or l > 100 for l in lengths):
            return False
        
        # Angles should be reasonable (10 - 170 degrees)
        if any(a < 10 or a > 170 for a in angles):
            return False
        
        return True
    
    def remove_duplicates(self, 
                         structures: List[Structure],
                         metadata_list: List[Dict],
                         similarity_threshold: float = 0.1) -> Tuple[List[Structure], List[Dict]]:
        """
        Remove duplicate structures using structural similarity matching.
        
        Args:
            structures: List of Structure objects.
            metadata_list: List of metadata dictionaries.
            similarity_threshold: Threshold for structure matching.
            
        Returns:
            Filtered lists of structures and metadata.
        """
        print("Removing duplicates using structural similarity...")
        
        unique_structures = []
        unique_metadata = []
        seen_indices = set()
        
        for i, (struct, meta) in enumerate(tqdm(zip(structures, metadata_list), 
                                                total=len(structures),
                                                desc="Checking duplicates")):
            if i in seen_indices:
                continue
            
            is_duplicate = False
            for j, unique_struct in enumerate(unique_structures):
                try:
                    if self.structure_matcher.fit(struct, unique_struct):
                        is_duplicate = True
                        # Keep the one with more complete metadata
                        if (meta.get("formation_energy_per_atom") is not None and
                            unique_metadata[j].get("formation_energy_per_atom") is None):
                            unique_metadata[j] = meta
                        break
                except:
                    continue
            
            if not is_duplicate:
                unique_structures.append(struct)
                unique_metadata.append(meta)
            else:
                seen_indices.add(i)
        
        print(f"Removed {len(structures) - len(unique_structures)} duplicates.")
        return unique_structures, unique_metadata
    
    def normalize_properties(self, 
                            metadata_list: List[Dict]) -> Tuple[List[Dict], Dict]:
        """
        Normalize property values.
        
        Args:
            metadata_list: List of metadata dictionaries.
            
        Returns:
            Normalized metadata list and scaler information.
        """
        print("Normalizing properties...")
        
        # Extract properties
        formation_energies = []
        band_gaps = []
        
        for meta in metadata_list:
            fe = meta.get("formation_energy_per_atom")
            bg = meta.get("band_gap")
            
            if fe is not None:
                formation_energies.append(fe)
            if bg is not None:
                band_gaps.append(bg)
        
        scaler_info = {}
        
        # Normalize formation energy (standardization)
        if formation_energies:
            fe_array = np.array(formation_energies).reshape(-1, 1)
            fe_scaler = StandardScaler()
            fe_scaler.fit(fe_array)
            
            fe_mean = float(fe_scaler.mean_[0])
            fe_std = float(fe_scaler.scale_[0])
            
            scaler_info["formation_energy"] = {
                "type": "standardization",
                "mean": fe_mean,
                "std": fe_std
            }
            
            # Apply normalization
            idx = 0
            for meta in metadata_list:
                if meta.get("formation_energy_per_atom") is not None:
                    normalized = (meta["formation_energy_per_atom"] - fe_mean) / fe_std
                    meta["formation_energy_per_atom_normalized"] = float(normalized)
                    idx += 1
        
        # Normalize bandgap (min-max scaling)
        if band_gaps:
            bg_array = np.array(band_gaps).reshape(-1, 1)
            bg_scaler = MinMaxScaler()
            bg_scaler.fit(bg_array)
            
            bg_min = float(bg_scaler.data_min_[0])
            bg_max = float(bg_scaler.data_max_[0])
            
            scaler_info["band_gap"] = {
                "type": "min_max",
                "min": bg_min,
                "max": bg_max
            }
            
            # Apply normalization
            idx = 0
            for meta in metadata_list:
                if meta.get("band_gap") is not None:
                    normalized = (meta["band_gap"] - bg_min) / (bg_max - bg_min)
                    meta["band_gap_normalized"] = float(normalized)
                    idx += 1
        
        print(f"Normalized {len(formation_energies)} formation energies and {len(band_gaps)} bandgaps.")
        return metadata_list, scaler_info
    
    def split_data(self, 
                   structures: List[Structure],
                   metadata_list: List[Dict]) -> Dict[str, Tuple[List[Structure], List[Dict]]]:
        """
        Split data into train/validation/test sets.
        
        Args:
            structures: List of Structure objects.
            metadata_list: List of metadata dictionaries.
            
        Returns:
            Dictionary with 'train', 'val', 'test' keys containing (structures, metadata) tuples.
        """
        print("Splitting data into train/val/test sets...")
        
        # Shuffle with fixed seed for reproducibility
        np.random.seed(42)
        indices = np.random.permutation(len(structures))
        
        n_total = len(structures)
        n_train = int(n_total * self.train_split)
        n_val = int(n_total * self.val_split)
        
        train_indices = indices[:n_train]
        val_indices = indices[n_train:n_train + n_val]
        test_indices = indices[n_train + n_val:]
        
        splits = {}
        for split_name, split_indices in [("train", train_indices),
                                          ("val", val_indices),
                                          ("test", test_indices)]:
            split_structures = [structures[i] for i in split_indices]
            split_metadata = [metadata_list[i] for i in split_indices]
            splits[split_name] = (split_structures, split_metadata)
            print(f"{split_name}: {len(split_structures)} structures")
        
        return splits
    
    def clean(self, 
              metadata_paths: List[Path],
              base_dir: Path,
              output_dir: Path) -> Dict:
        """
        Run complete cleaning pipeline.
        
        Args:
            metadata_paths: List of paths to metadata JSON files.
            base_dir: Base directory for CIF files.
            output_dir: Output directory for cleaned data.
            
        Returns:
            Dictionary with cleaning statistics and scaler info.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load metadata
        metadata_list = self.load_metadata(metadata_paths)
        
        # Load and validate structures
        print("Loading and validating structures...")
        valid_structures = []
        valid_metadata = []
        
        for meta in tqdm(metadata_list, desc="Validating structures"):
            structure = self.load_structure(meta, base_dir)
            if structure is None:
                continue
            
            if self.validate_structure(structure, meta):
                valid_structures.append(structure)
                valid_metadata.append(meta)
        
        print(f"Validated {len(valid_structures)}/{len(metadata_list)} structures.")
        
        # Remove duplicates
        unique_structures, unique_metadata = self.remove_duplicates(
            valid_structures, valid_metadata
        )
        
        # Normalize properties
        normalized_metadata, scaler_info = self.normalize_properties(unique_metadata)
        
        # Split data
        splits = self.split_data(unique_structures, normalized_metadata)
        
        # Save cleaned data
        for split_name, (structures, metadata) in splits.items():
            # Save structures as CIF files
            split_cif_dir = output_dir / f"{split_name}_cif"
            split_cif_dir.mkdir(exist_ok=True)
            
            for struct, meta in zip(structures, metadata):
                cif_filename = f"{meta.get('material_id', meta.get('matbench_id', 'unknown'))}.cif"
                cif_path = split_cif_dir / cif_filename
                struct.to(fmt="cif", filename=str(cif_path))
                meta["cif_file"] = str(cif_path.relative_to(output_dir))
            
            # Save metadata
            metadata_path = output_dir / f"{split_name}_metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)
        
        # Save scaler info
        scaler_path = output_dir / "scaler_info.json"
        with open(scaler_path, "w") as f:
            json.dump(scaler_info, f, indent=2)
        
        stats = {
            "total_loaded": len(metadata_list),
            "valid_structures": len(valid_structures),
            "unique_structures": len(unique_structures),
            "train_size": len(splits["train"][0]),
            "val_size": len(splits["val"][0]),
            "test_size": len(splits["test"][0])
        }
        
        print(f"\nCleaning complete!")
        print(f"Statistics: {stats}")
        
        return {"stats": stats, "scaler_info": scaler_info}


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Clean and preprocess crystal structure data")
    parser.add_argument("--metadata-files", type=str, nargs="+", required=True,
                       help="Paths to metadata JSON files")
    parser.add_argument("--base-dir", type=str, default="data/raw",
                       help="Base directory for CIF files")
    parser.add_argument("--output-dir", type=str, default="data/processed",
                       help="Output directory for cleaned data")
    parser.add_argument("--max-atoms", type=int, default=20,
                       help="Maximum atoms per unit cell")
    
    args = parser.parse_args()
    
    cleaner = DataCleaner(max_atoms=args.max_atoms)
    cleaner.clean(
        metadata_paths=[Path(p) for p in args.metadata_files],
        base_dir=Path(args.base_dir),
        output_dir=Path(args.output_dir)
    )


if __name__ == "__main__":
    main()
