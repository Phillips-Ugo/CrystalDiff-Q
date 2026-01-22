"""
Chemical space constraints for crystal structure generation.
"""

import torch
import numpy as np
from typing import List, Set, Optional
from pymatgen.core import Structure, Lattice


class ChemicalSpaceConstraints:
    """Constraints for chemical space exploration."""
    
    def __init__(self,
                 max_atoms: int = 20,
                 allowed_elements: Optional[List[str]] = None,
                 min_bond_distance: float = 1.0,
                 max_bond_distance: float = 5.0,
                 min_lattice_length: float = 2.0,
                 max_lattice_length: float = 50.0,
                 min_lattice_angle: float = 30.0,
                 max_lattice_angle: float = 150.0):
        """
        Initialize constraints.
        
        Args:
            max_atoms: Maximum atoms per unit cell.
            allowed_elements: List of allowed element symbols. If None, allow all.
            min_bond_distance: Minimum interatomic distance (Angstrom).
            max_bond_distance: Maximum interatomic distance (Angstrom).
            min_lattice_length: Minimum lattice parameter length (Angstrom).
            max_lattice_length: Maximum lattice parameter length (Angstrom).
            min_lattice_angle: Minimum lattice angle (degrees).
            max_lattice_angle: Maximum lattice angle (degrees).
        """
        self.max_atoms = max_atoms
        self.allowed_elements = set(allowed_elements) if allowed_elements else None
        self.min_bond_distance = min_bond_distance
        self.max_bond_distance = max_bond_distance
        self.min_lattice_length = min_lattice_length
        self.max_lattice_length = max_lattice_length
        self.min_lattice_angle = min_lattice_angle
        self.max_lattice_angle = max_lattice_angle
    
    def check_atom_count(self, num_atoms: int) -> bool:
        """Check if atom count is within limits."""
        return num_atoms <= self.max_atoms
    
    def check_elements(self, element_symbols: List[str]) -> bool:
        """Check if all elements are allowed."""
        if self.allowed_elements is None:
            return True
        return all(elem in self.allowed_elements for elem in element_symbols)
    
    def check_bond_distances(self, structure: Structure) -> bool:
        """Check if interatomic distances are reasonable."""
        distances = structure.distance_matrix
        
        # Check minimum distance (no overlapping atoms)
        min_dist = distances[distances > 0].min()
        if min_dist < self.min_bond_distance:
            return False
        
        # Check maximum distance (atoms not too far apart)
        max_dist = distances.max()
        if max_dist > self.max_bond_distance * structure.num_sites:
            return False
        
        return True
    
    def check_lattice_parameters(self, structure: Structure) -> bool:
        """Check if lattice parameters are reasonable."""
        lattice = structure.lattice
        
        # Check lengths
        lengths = lattice.abc
        if any(l < self.min_lattice_length or l > self.max_lattice_length for l in lengths):
            return False
        
        # Check angles
        angles = lattice.angles
        if any(a < self.min_lattice_angle or a > self.max_lattice_angle for a in angles):
            return False
        
        return True
    
    def validate_structure(self, structure: Structure) -> tuple[bool, str]:
        """
        Validate structure against all constraints.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Tuple of (is_valid, error_message).
        """
        # Check atom count
        if not self.check_atom_count(len(structure)):
            return False, f"Too many atoms: {len(structure)} > {self.max_atoms}"
        
        # Check elements
        element_symbols = [site.specie.symbol for site in structure]
        if not self.check_elements(element_symbols):
            invalid = [e for e in element_symbols if e not in self.allowed_elements]
            return False, f"Invalid elements: {invalid}"
        
        # Check bond distances
        if not self.check_bond_distances(structure):
            return False, "Bond distances out of range"
        
        # Check lattice parameters
        if not self.check_lattice_parameters(structure):
            return False, "Lattice parameters out of range"
        
        return True, "Valid"
    
    def filter_atomic_types(self, atomic_types: torch.Tensor, element_to_idx: dict) -> torch.Tensor:
        """
        Filter atomic types to only include allowed elements.
        
        Args:
            atomic_types: One-hot atomic types tensor.
            element_to_idx: Mapping from element symbols to indices.
            
        Returns:
            Filtered atomic types tensor.
        """
        if self.allowed_elements is None:
            return atomic_types
        
        # Create mask for allowed elements
        allowed_indices = torch.zeros(atomic_types.size(-1), dtype=torch.bool)
        for elem in self.allowed_elements:
            if elem in element_to_idx:
                allowed_indices[element_to_idx[elem]] = True
        
        # Apply mask
        filtered = atomic_types.clone()
        filtered[..., ~allowed_indices] = 0
        
        # Renormalize
        row_sums = filtered.sum(dim=-1, keepdim=True)
        filtered = filtered / (row_sums + 1e-8)
        
        return filtered
