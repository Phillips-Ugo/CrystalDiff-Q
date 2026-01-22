"""
MatBench integration for standardized material property benchmarks.

This script downloads MatBench datasets and aligns them with Materials Project format.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from matbench.bench import MatbenchBenchmark
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from tqdm import tqdm


class MatBenchCollector:
    """Collector for MatBench data."""
    
    def __init__(self, output_dir: str = "data/raw"):
        """
        Initialize the collector.
        
        Args:
            output_dir: Directory to save collected data.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.cif_dir = self.output_dir / "matbench_cif_files"
        self.cif_dir.mkdir(exist_ok=True)
    
    def download_matbench(self, 
                         dataset_name: str = "matbench_mp_e_form",
                         max_atoms: int = 20) -> pd.DataFrame:
        """
        Download MatBench dataset.
        
        Args:
            dataset_name: Name of MatBench dataset.
                         Options: 'matbench_mp_e_form', 'matbench_mp_gap', etc.
            max_atoms: Maximum atoms per unit cell to include.
            
        Returns:
            DataFrame with structures and properties.
        """
        print(f"Downloading MatBench dataset: {dataset_name}")
        
        # Initialize MatBench benchmark
        mb = MatbenchBenchmark(autoload=False, subset=[dataset_name])
        mb.load()
        
        # Get the specific task
        task = mb.tasks[0]
        
        # Load data
        train_inputs, train_outputs = task.get_train_and_val_data()
        test_inputs, test_outputs = task.get_test_data()
        
        # Combine train and test
        all_inputs = train_inputs + test_inputs
        all_outputs = list(train_outputs) + list(test_outputs)
        
        # Convert to DataFrame
        data = []
        for struct, prop in zip(all_inputs, all_outputs):
            num_atoms = len(struct)
            if num_atoms <= max_atoms:
                data.append({
                    "structure": struct,
                    "property": prop,
                    "num_atoms": num_atoms,
                    "formula": struct.formula
                })
        
        df = pd.DataFrame(data)
        print(f"Loaded {len(df)} structures with ≤{max_atoms} atoms from {dataset_name}")
        
        return df
    
    def save_structure(self, structure: Structure, index: int, 
                      property_value: float, dataset_name: str) -> Dict:
        """Save structure as CIF file and return metadata."""
        formula = structure.formula.replace(" ", "")
        cif_filename = f"{dataset_name}_{index:06d}_{formula}.cif"
        cif_path = self.cif_dir / cif_filename
        
        # Save CIF file
        writer = CifWriter(structure)
        writer.write_file(str(cif_path))
        
        # Create metadata
        metadata = {
            "matbench_id": f"{dataset_name}_{index:06d}",
            "formula": structure.formula,
            "property_value": float(property_value),
            "num_atoms": len(structure),
            "cif_file": str(cif_path.relative_to(self.output_dir)),
            "dataset": dataset_name
        }
        
        return metadata
    
    def collect_and_save(self, 
                        dataset_names: Optional[List[str]] = None,
                        max_atoms: int = 20):
        """
        Collect MatBench datasets and save to disk.
        
        Args:
            dataset_names: List of dataset names. If None, uses default datasets.
            max_atoms: Maximum atoms per unit cell.
        """
        if dataset_names is None:
            # Default datasets: formation energy and bandgap
            dataset_names = ["matbench_mp_e_form", "matbench_mp_gap"]
        
        all_metadata = []
        
        for dataset_name in dataset_names:
            try:
                print(f"\nProcessing {dataset_name}...")
                df = self.download_matbench(dataset_name, max_atoms=max_atoms)
                
                # Determine property name
                if "e_form" in dataset_name:
                    property_name = "formation_energy_per_atom"
                elif "gap" in dataset_name:
                    property_name = "band_gap"
                else:
                    property_name = "property"
                
                # Save structures and collect metadata
                metadata_list = []
                for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Saving {dataset_name}"):
                    try:
                        metadata = self.save_structure(
                            row["structure"],
                            idx,
                            row["property"],
                            dataset_name
                        )
                        metadata[property_name] = metadata.pop("property_value")
                        metadata_list.append(metadata)
                    except Exception as e:
                        print(f"Error saving structure {idx}: {e}")
                        continue
                
                all_metadata.extend(metadata_list)
                print(f"Saved {len(metadata_list)} structures from {dataset_name}")
                
            except Exception as e:
                print(f"Error processing {dataset_name}: {e}")
                continue
        
        # Save combined metadata
        metadata_path = self.output_dir / "matbench_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(all_metadata, f, indent=2)
        
        print(f"\nTotal: Saved {len(all_metadata)} structures from MatBench")
        print(f"Metadata saved to {metadata_path}")
        
        return all_metadata


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Collect data from MatBench")
    parser.add_argument("--datasets", type=str, nargs="+", default=None,
                       help="MatBench dataset names (default: matbench_mp_e_form, matbench_mp_gap)")
    parser.add_argument("--max-atoms", type=int, default=20,
                       help="Maximum atoms per unit cell (default: 20)")
    parser.add_argument("--output-dir", type=str, default="data/raw",
                       help="Output directory (default: data/raw)")
    
    args = parser.parse_args()
    
    collector = MatBenchCollector(output_dir=args.output_dir)
    collector.collect_and_save(
        dataset_names=args.datasets,
        max_atoms=args.max_atoms
    )


if __name__ == "__main__":
    main()
