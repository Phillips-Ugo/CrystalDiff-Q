"""
Optional DFT validation for top candidates.
"""

import json
from pathlib import Path
from typing import List, Dict, Optional
from pymatgen.core import Structure


class DFTValidator:
    """DFT validation using ASE calculators."""
    
    def __init__(self, calculator_type: str = "vasp", calculator_params: Optional[Dict] = None):
        """
        Initialize DFT validator.
        
        Args:
            calculator_type: Type of DFT calculator ('vasp', 'espresso', etc.).
            calculator_params: Parameters for calculator.
        """
        self.calculator_type = calculator_type
        self.calculator_params = calculator_params or {}
        self.calculator = None
        
        # Try to initialize calculator
        try:
            from ase.calculators.vasp import Vasp
            from ase.calculators.espresso import Espresso
            
            if calculator_type.lower() == "vasp":
                self.calculator_class = Vasp
            elif calculator_type.lower() == "espresso":
                self.calculator_class = Espresso
            else:
                self.calculator_class = None
        except ImportError:
            print("Warning: ASE calculators not available. DFT validation will be skipped.")
            self.calculator_class = None
    
    def structure_to_ase(self, structure: Structure):
        """Convert Pymatgen structure to ASE atoms."""
        try:
            from ase import Atoms
            from pymatgen.io.ase import AseAtomsAdaptor
            
            adaptor = AseAtomsAdaptor()
            atoms = adaptor.get_atoms(structure)
            return atoms
        except Exception as e:
            print(f"Error converting structure to ASE: {e}")
            return None
    
    def calculate_formation_energy(self, structure: Structure) -> Optional[float]:
        """
        Calculate formation energy using DFT.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Formation energy per atom, or None if calculation fails.
        """
        if self.calculator_class is None:
            return None
        
        try:
            atoms = self.structure_to_ase(structure)
            if atoms is None:
                return None
            
            # Set up calculator
            calculator = self.calculator_class(**self.calculator_params)
            atoms.set_calculator(calculator)
            
            # Run calculation
            energy = atoms.get_potential_energy()
            
            # Calculate formation energy (simplified - would need reference energies)
            # For now, just return total energy per atom
            formation_energy_per_atom = energy / len(atoms)
            
            return formation_energy_per_atom
        
        except Exception as e:
            print(f"Error in DFT calculation: {e}")
            return None
    
    def calculate_bandgap(self, structure: Structure) -> Optional[float]:
        """
        Calculate bandgap using DFT.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Bandgap in eV, or None if calculation fails.
        """
        if self.calculator_class is None:
            return None
        
        try:
            atoms = self.structure_to_ase(structure)
            if atoms is None:
                return None
            
            # Set up calculator with band structure calculation
            calculator = self.calculator_class(**self.calculator_params)
            atoms.set_calculator(calculator)
            
            # Run calculation
            # Note: This is a simplified version - full bandgap calculation
            # would require band structure calculation
            energy = atoms.get_potential_energy()
            
            # For now, return None (would need proper band structure calculation)
            return None
        
        except Exception as e:
            print(f"Error in DFT bandgap calculation: {e}")
            return None
    
    def validate_structure(self, structure: Structure, properties: List[str] = ["formation_energy"]) -> Dict:
        """
        Validate structure using DFT.
        
        Args:
            structure: Pymatgen Structure object.
            properties: List of properties to calculate.
            
        Returns:
            Dictionary with DFT results.
        """
        results = {
            "structure": structure,
            "formula": structure.formula,
            "dft_results": {}
        }
        
        if "formation_energy" in properties:
            fe = self.calculate_formation_energy(structure)
            results["dft_results"]["formation_energy_per_atom"] = fe
        
        if "band_gap" in properties:
            bg = self.calculate_bandgap(structure)
            results["dft_results"]["band_gap"] = bg
        
        return results


def validate_top_candidates(candidates_metadata_path: Path,
                           top_n: int = 10,
                           calculator_type: str = "vasp",
                           output_path: Optional[Path] = None) -> List[Dict]:
    """
    Validate top N candidates using DFT.
    
    Args:
        candidates_metadata_path: Path to candidates metadata JSON.
        top_n: Number of top candidates to validate.
        calculator_type: Type of DFT calculator.
        output_path: Optional path to save results.
        
    Returns:
        List of validation result dictionaries.
    """
    # Load candidates
    with open(candidates_metadata_path, "r") as f:
        candidates = json.load(f)
    
    # Sort by error (closest to target)
    candidates.sort(key=lambda x: x.get("error", float("inf")))
    
    # Get top N
    top_candidates = candidates[:top_n]
    
    print(f"Validating top {len(top_candidates)} candidates using DFT...")
    
    # Load structures
    base_dir = candidates_metadata_path.parent
    structures = []
    for candidate in top_candidates:
        cif_path = base_dir / candidate["cif_file"]
        if cif_path.exists():
            structure = Structure.from_file(str(cif_path))
            structures.append((structure, candidate))
        else:
            print(f"Warning: CIF file not found: {cif_path}")
    
    # Validate
    validator = DFTValidator(calculator_type=calculator_type)
    results = []
    
    for structure, candidate in structures:
        dft_result = validator.validate_structure(structure, properties=["formation_energy"])
        
        # Compare predicted vs calculated
        comparison = {
            "candidate_id": candidate.get("candidate_id"),
            "formula": candidate.get("formula"),
            "predicted_formation_energy": candidate.get("predictions", {}).get("formation_energy"),
            "dft_formation_energy": dft_result.get("dft_results", {}).get("formation_energy_per_atom"),
            "error": abs(
                candidate.get("predictions", {}).get("formation_energy", 0) -
                (dft_result.get("dft_results", {}).get("formation_energy_per_atom") or 0)
            )
        }
        results.append(comparison)
    
    # Save results
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"DFT validation results saved to {output_path}")
    
    return results
