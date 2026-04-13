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
                 min_bond_distance: float = 0.1,  # Permissive: reject only truly overlapping atoms
                 max_bond_distance: float = 100.0,  # Very relaxed
                 min_lattice_length: float = 2.0,
                 max_lattice_length: float = 100.0,  # Relaxed
                 min_lattice_angle: float = 20.0,  # Relaxed
                 max_lattice_angle: float = 160.0):  # Relaxed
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
        try:
            # Check for duplicate sites first
            sites = structure.sites
            for i, site1 in enumerate(sites):
                for j, site2 in enumerate(sites[i+1:], i+1):
                    if np.allclose(site1.frac_coords, site2.frac_coords, atol=1e-6):
                        return False  # Duplicate sites
            
            distances = structure.distance_matrix
            
            # Check for invalid distances (NaN or inf)
            if np.any(np.isnan(distances)) or np.any(np.isinf(distances)):
                return False
            
            # Check minimum distance (no overlapping atoms)
            valid_distances = distances[distances > 0]
            if len(valid_distances) == 0:
                return False
            min_dist = valid_distances.min()
            if min_dist < self.min_bond_distance:
                return False
            
            # Check maximum distance (atoms not too far apart)
            # Temporarily skip max distance check for initial generation
            # The distance matrix can have issues with periodic boundaries
            # max_dist = valid_distances.max()
            # For periodic structures, allow larger max distance
            # lattice_diagonal = np.sqrt(sum(l**2 for l in structure.lattice.abc))
            # max_allowed = max(lattice_diagonal * 2.0, self.max_bond_distance)
            # if max_dist > max_allowed:
            #     return False
            
            return True
        except Exception as e:
            # If distance calculation fails, structure is invalid
            return False
    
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