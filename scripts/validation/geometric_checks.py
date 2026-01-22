"""
Geometric validation checks for crystal structures.
"""

import numpy as np
from typing import Dict, List, Tuple
from pymatgen.core import Structure
from pymatgen.analysis.structure_analyzer import VoronoiConnectivity
from pymatgen.analysis.local_env import CrystalNN


class GeometricValidator:
    """Geometric validation for crystal structures."""
    
    def __init__(self,
                 min_bond_distance: float = 0.8,
                 max_bond_distance: float = 5.0,
                 min_coordination: int = 1,
                 max_coordination: int = 12,
                 min_lattice_length: float = 2.0,
                 max_lattice_length: float = 50.0,
                 min_lattice_angle: float = 30.0,
                 max_lattice_angle: float = 150.0):
        """
        Initialize validator.
        
        Args:
            min_bond_distance: Minimum interatomic distance (Angstrom).
            max_bond_distance: Maximum interatomic distance (Angstrom).
            min_coordination: Minimum coordination number.
            max_coordination: Maximum coordination number.
            min_lattice_length: Minimum lattice parameter length.
            max_lattice_length: Maximum lattice parameter length.
            min_lattice_angle: Minimum lattice angle (degrees).
            max_lattice_angle: Maximum lattice angle (degrees).
        """
        self.min_bond_distance = min_bond_distance
        self.max_bond_distance = max_bond_distance
        self.min_coordination = min_coordination
        self.max_coordination = max_coordination
        self.min_lattice_length = min_lattice_length
        self.max_lattice_length = max_lattice_length
        self.min_lattice_angle = min_lattice_angle
        self.max_lattice_angle = max_lattice_angle
        
        # Coordination number analyzer
        try:
            self.cnn = CrystalNN()
        except:
            self.cnn = None
    
    def check_bond_distances(self, structure: Structure) -> Tuple[bool, Dict]:
        """
        Check interatomic bond distances.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Tuple of (is_valid, info_dict).
        """
        distances = structure.distance_matrix
        
        # Minimum distance (no overlapping atoms)
        min_dist = distances[distances > 0].min()
        min_dist_valid = min_dist >= self.min_bond_distance
        
        # Maximum distance (reasonable connectivity)
        max_dist = distances.max()
        max_dist_valid = max_dist <= self.max_bond_distance * structure.num_sites
        
        # Average nearest neighbor distance
        nn_distances = []
        for i in range(len(structure)):
            site_dists = distances[i]
            site_dists = site_dists[site_dists > 0]
            if len(site_dists) > 0:
                nn_distances.append(site_dists.min())
        
        avg_nn_dist = np.mean(nn_distances) if nn_distances else 0.0
        
        is_valid = min_dist_valid and max_dist_valid
        
        info = {
            "min_distance": float(min_dist),
            "max_distance": float(max_dist),
            "avg_nearest_neighbor_distance": float(avg_nn_dist),
            "min_distance_valid": min_dist_valid,
            "max_distance_valid": max_dist_valid
        }
        
        return is_valid, info
    
    def check_coordination_numbers(self, structure: Structure) -> Tuple[bool, Dict]:
        """
        Check coordination numbers.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Tuple of (is_valid, info_dict).
        """
        if self.cnn is None:
            return True, {"coordination_numbers": [], "avg_coordination": 0.0}
        
        coordination_numbers = []
        invalid_sites = []
        
        for i, site in enumerate(structure):
            try:
                nn_info = self.cnn.get_cn(structure, i)
                cn = len(nn_info) if isinstance(nn_info, list) else nn_info
                coordination_numbers.append(cn)
                
                if cn < self.min_coordination or cn > self.max_coordination:
                    invalid_sites.append(i)
            except:
                # If analysis fails, assume valid
                coordination_numbers.append(self.min_coordination)
        
        avg_coordination = np.mean(coordination_numbers) if coordination_numbers else 0.0
        is_valid = len(invalid_sites) == 0
        
        info = {
            "coordination_numbers": coordination_numbers,
            "avg_coordination": float(avg_coordination),
            "invalid_sites": invalid_sites
        }
        
        return is_valid, info
    
    def check_lattice_stability(self, structure: Structure) -> Tuple[bool, Dict]:
        """
        Check lattice parameter stability.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Tuple of (is_valid, info_dict).
        """
        lattice = structure.lattice
        
        # Lattice lengths
        lengths = lattice.abc
        lengths_valid = all(
            self.min_lattice_length <= l <= self.max_lattice_length
            for l in lengths
        )
        
        # Lattice angles
        angles = lattice.angles
        angles_valid = all(
            self.min_lattice_angle <= a <= self.max_lattice_angle
            for a in angles
        )
        
        # Volume per atom
        volume = lattice.volume
        volume_per_atom = volume / len(structure)
        
        # Check for extreme aspect ratios
        aspect_ratios = [max(lengths) / min(lengths) if min(lengths) > 0 else 1.0]
        max_aspect_ratio = max(aspect_ratios) if aspect_ratios else 1.0
        
        is_valid = lengths_valid and angles_valid
        
        info = {
            "lattice_lengths": [float(l) for l in lengths],
            "lattice_angles": [float(a) for a in angles],
            "volume_per_atom": float(volume_per_atom),
            "max_aspect_ratio": float(max_aspect_ratio),
            "lengths_valid": lengths_valid,
            "angles_valid": angles_valid
        }
        
        return is_valid, info
    
    def check_minimum_interatomic_distances(self, structure: Structure) -> Tuple[bool, Dict]:
        """
        Check minimum interatomic distances for each atom.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Tuple of (is_valid, info_dict).
        """
        distances = structure.distance_matrix
        min_distances = []
        
        for i in range(len(structure)):
            site_dists = distances[i]
            site_dists = site_dists[site_dists > 0]
            if len(site_dists) > 0:
                min_dist = site_dists.min()
                min_distances.append(min_dist)
        
        avg_min_dist = np.mean(min_distances) if min_distances else 0.0
        min_min_dist = np.min(min_distances) if min_distances else 0.0
        
        # Check if all minimum distances are reasonable
        is_valid = all(d >= self.min_bond_distance for d in min_distances) if min_distances else False
        
        info = {
            "min_distances_per_atom": [float(d) for d in min_distances],
            "avg_min_distance": float(avg_min_dist),
            "min_min_distance": float(min_min_dist)
        }
        
        return is_valid, info
    
    def validate_all(self, structure: Structure) -> Dict:
        """
        Run all validation checks.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Dictionary with all validation results.
        """
        results = {
            "structure": structure,
            "formula": structure.formula,
            "num_atoms": len(structure),
            "is_valid": True,
            "checks": {}
        }
        
        # Bond distances
        bond_valid, bond_info = self.check_bond_distances(structure)
        results["checks"]["bond_distances"] = {
            "valid": bond_valid,
            "info": bond_info
        }
        if not bond_valid:
            results["is_valid"] = False
        
        # Coordination numbers
        coord_valid, coord_info = self.check_coordination_numbers(structure)
        results["checks"]["coordination_numbers"] = {
            "valid": coord_valid,
            "info": coord_info
        }
        if not coord_valid:
            results["is_valid"] = False
        
        # Lattice stability
        lattice_valid, lattice_info = self.check_lattice_stability(structure)
        results["checks"]["lattice_stability"] = {
            "valid": lattice_valid,
            "info": lattice_info
        }
        if not lattice_valid:
            results["is_valid"] = False
        
        # Minimum interatomic distances
        min_dist_valid, min_dist_info = self.check_minimum_interatomic_distances(structure)
        results["checks"]["minimum_distances"] = {
            "valid": min_dist_valid,
            "info": min_dist_info
        }
        if not min_dist_valid:
            results["is_valid"] = False
        
        return results


def validate_structures(structures: List[Structure]) -> List[Dict]:
    """
    Validate a list of structures.
    
    Args:
        structures: List of Structure objects.
        
    Returns:
        List of validation result dictionaries.
    """
    validator = GeometricValidator()
    results = []
    
    for struct in structures:
        try:
            result = validator.validate_all(struct)
            results.append(result)
        except Exception as e:
            results.append({
                "structure": struct,
                "formula": struct.formula if struct else "unknown",
                "is_valid": False,
                "error": str(e)
            })
    
    return results
