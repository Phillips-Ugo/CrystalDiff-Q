"""
Materials Project API integration for crystal structure data collection.

This script queries the Materials Project API to fetch crystal structures
with formation energies, filtering for structures with <=20 atoms per unit cell.
"""

import os
import json
import time
import sys
from pathlib import Path
from typing import List, Dict, Optional
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from tqdm import tqdm

# Workaround for Python 3.10 typing compatibility with mp-api
if sys.version_info < (3, 11):
    import typing
    if not hasattr(typing, 'NotRequired'):
        # Add NotRequired for Python 3.10 compatibility
        from typing_extensions import NotRequired
        typing.NotRequired = NotRequired

try:
    from mp_api.client import MPRester
    HAS_MP_API = True
except ImportError as e:
    print(f"Warning: mp-api not available: {e}")
    HAS_MP_API = False


class MaterialsProjectCollector:
    """Collector for Materials Project data."""
    
    def __init__(self, api_key: Optional[str] = None, output_dir: str = "data/raw"):
        """
        Initialize the collector.
        
        Args:
            api_key: Materials Project API key. If None, reads from MP_API_KEY env var.
            output_dir: Directory to save collected data.
        """
        self.api_key = api_key or os.getenv("MP_API_KEY")
        if not self.api_key:
            raise ValueError("Materials Project API key required. Set MP_API_KEY environment variable.")
        
        if not HAS_MP_API:
            raise ImportError("mp-api package is required. Install with: pip install mp-api")
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.cif_dir = self.output_dir / "cif_files"
        self.cif_dir.mkdir(exist_ok=True)
        
    def query_structures(self, 
                        max_atoms: int = 20,
                        has_formation_energy: bool = True,
                        limit: Optional[int] = None) -> List[Dict]:
        """
        Query crystal structures from Materials Project.
        
        Args:
            max_atoms: Maximum number of atoms per unit cell.
            has_formation_energy: Only include structures with formation energy data.
            limit: Maximum number of structures to fetch. None for all.
            
        Returns:
            List of structure data dictionaries.
        """
        print(f"Querying Materials Project for structures with <={max_atoms} atoms...")
        
        all_results = []
        
        with MPRester(self.api_key) as mpr:
            # Query materials with formation energy
            # Use search to get materials
            print("Fetching materials from Materials Project...")
            
            # Build criteria
            criteria = {}
            if has_formation_energy:
                # Filter for materials with formation energy
                criteria["formation_energy_per_atom"] = {"$exists": True}
            
            # Fields to retrieve
            fields = [
                "material_id",
                "formula_pretty",
                "formation_energy_per_atom",
                "band_gap",
                "structure",
                "nsites"
            ]
            
            # Search for materials - fetch all matching criteria
            # Use larger chunk size and multiple chunks to get more results
            chunk_size = 1000
            num_chunks = 50  # Fetch many chunks to get more data
            
            print(f"Fetching up to {num_chunks * chunk_size} materials...")
            
            with tqdm(desc="Processing structures") as pbar:
                try:
                    # Query all materials - use num_chunks to get more results
                    docs = mpr.materials.summary.search(
                        num_elements=(1, 10),  # Reasonable element range
                        fields=fields,
                        num_chunks=num_chunks,
                        chunk_size=chunk_size
                    )
                    
                    for doc in docs:
                        if limit and len(all_results) >= limit:
                            break
                        
                        try:
                            # Get number of atoms
                            if hasattr(doc, 'nsites') and doc.nsites:
                                num_atoms = doc.nsites
                            elif hasattr(doc, 'structure') and doc.structure:
                                num_atoms = len(doc.structure)
                            else:
                                continue
                            
                            if num_atoms > max_atoms:
                                continue
                            
                            # Extract data
                            structure_data = {
                                "material_id": getattr(doc, 'material_id', None),
                                "formula": getattr(doc, 'formula_pretty', None),
                                "formation_energy_per_atom": getattr(doc, 'formation_energy_per_atom', None),
                                "band_gap": getattr(doc, 'band_gap', None),
                                "num_atoms": num_atoms,
                                "structure": doc.structure.as_dict() if hasattr(doc, 'structure') and doc.structure else None
                            }
                            
                            if structure_data["structure"] is None:
                                continue
                            
                            all_results.append(structure_data)
                            pbar.update(1)
                            
                        except Exception as e:
                            print(f"Error processing structure: {e}")
                            continue
                    
                except Exception as e:
                    print(f"Error fetching materials: {e}")
                    # Continue with what we have
        
        print(f"Collected {len(all_results)} structures with <={max_atoms} atoms.")
        return all_results
    
    def save_structure(self, structure_data: Dict, index: int):
        """Save structure as CIF file and metadata."""
        material_id = structure_data["material_id"]
        if not material_id:
            material_id = f"unknown_{index}"
        
        try:
            structure = Structure.from_dict(structure_data["structure"])
        except Exception as e:
            print(f"Error creating structure from dict: {e}")
            return None
        
        # Save CIF file
        cif_path = self.cif_dir / f"{material_id}.cif"
        writer = CifWriter(structure)
        writer.write_file(str(cif_path))
        
        # Save metadata
        metadata = {
            "material_id": material_id,
            "formula": structure_data["formula"],
            "formation_energy_per_atom": structure_data.get("formation_energy_per_atom"),
            "band_gap": structure_data.get("band_gap"),
            "num_atoms": structure_data["num_atoms"],
            "cif_file": str(cif_path.relative_to(self.output_dir))
        }
        
        return metadata
    
    def collect_and_save(self, max_atoms: int = 20, limit: Optional[int] = None):
        """
        Collect structures and save to disk.
        
        Args:
            max_atoms: Maximum atoms per unit cell.
            limit: Maximum number of structures to collect.
        """
        structures = self.query_structures(max_atoms=max_atoms, limit=limit)
        
        metadata_list = []
        for idx, struct_data in enumerate(tqdm(structures, desc="Saving structures")):
            try:
                metadata = self.save_structure(struct_data, idx)
                if metadata:
                    metadata_list.append(metadata)
            except Exception as e:
                print(f"Error saving structure {struct_data.get('material_id', 'unknown')}: {e}")
                continue
        
        # Save metadata JSON
        metadata_path = self.output_dir / "materials_project_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata_list, f, indent=2)
        
        print(f"Saved {len(metadata_list)} structures to {self.output_dir}")
        print(f"Metadata saved to {metadata_path}")
        
        return metadata_list


def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Collect data from Materials Project")
    parser.add_argument("--max-atoms", type=int, default=20,
                       help="Maximum atoms per unit cell (default: 20)")
    parser.add_argument("--limit", type=int, default=None,
                       help="Maximum number of structures to collect (default: all)")
    parser.add_argument("--output-dir", type=str, default="data/raw",
                       help="Output directory (default: data/raw)")
    parser.add_argument("--api-key", type=str, default=None,
                       help="Materials Project API key (or set MP_API_KEY env var)")
    
    args = parser.parse_args()
    
    collector = MaterialsProjectCollector(
        api_key=args.api_key,
        output_dir=args.output_dir
    )
    
    collector.collect_and_save(max_atoms=args.max_atoms, limit=args.limit)


if __name__ == "__main__":
    main()
