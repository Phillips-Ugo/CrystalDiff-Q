"""
Visualization tools for crystal structures.
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import List, Optional
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter


def visualize_structure_2d(structure: Structure, 
                          output_path: Optional[Path] = None,
                          show_bonds: bool = True,
                          figsize: tuple = (10, 10)):
    """
    Create 2D visualization of crystal structure.
    
    Args:
        structure: Pymatgen Structure object.
        output_path: Optional path to save figure.
        show_bonds: Whether to show bonds.
        figsize: Figure size.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    # Project to 2D (use first two coordinates)
    coords = np.array([site.coords for site in structure])
    x = coords[:, 0]
    y = coords[:, 1]
    
    # Plot atoms
    for i, site in enumerate(structure):
        ax.scatter(x[i], y[i], s=200, alpha=0.7, label=site.specie.symbol)
    
    # Plot bonds if requested
    if show_bonds:
        distances = structure.distance_matrix
        for i in range(len(structure)):
            for j in range(i + 1, len(structure)):
                if distances[i, j] < 3.0:  # Bond threshold
                    ax.plot([x[i], x[j]], [y[i], y[j]], 'k-', alpha=0.3, linewidth=0.5)
    
    ax.set_xlabel("X (Angstrom)")
    ax.set_ylabel("Y (Angstrom)")
    ax.set_title(f"Crystal Structure: {structure.formula}")
    ax.grid(True, alpha=0.3)
    ax.axis("equal")
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def visualize_property_distribution(predictions: List[float],
                                   property_name: str,
                                   output_path: Optional[Path] = None):
    """
    Visualize distribution of predicted properties.
    
    Args:
        predictions: List of predicted property values.
        property_name: Name of property.
        output_path: Optional path to save figure.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    ax.hist(predictions, bins=50, alpha=0.7, edgecolor="black")
    ax.set_xlabel(f"{property_name}")
    ax.set_ylabel("Frequency")
    ax.set_title(f"Distribution of {property_name}")
    ax.grid(True, alpha=0.3)
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def visualize_predicted_vs_target(predicted: List[float],
                                  target: float,
                                  property_name: str,
                                  output_path: Optional[Path] = None):
    """
    Visualize predicted values vs target.
    
    Args:
        predicted: List of predicted values.
        target: Target value.
        property_name: Name of property.
        output_path: Optional path to save figure.
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    
    errors = [abs(p - target) for p in predicted]
    
    ax.scatter(predicted, errors, alpha=0.5)
    ax.axvline(target, color='r', linestyle='--', label=f'Target: {target:.3f}')
    ax.set_xlabel(f"Predicted {property_name}")
    ax.set_ylabel("Absolute Error")
    ax.set_title(f"Predicted {property_name} vs Target")
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def create_structure_gallery(structures: List[Structure],
                            output_dir: Path,
                            max_structures: int = 20):
    """
    Create a gallery of structure visualizations.
    
    Args:
        structures: List of structures to visualize.
        output_dir: Output directory for images.
        max_structures: Maximum number of structures to visualize.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for i, structure in enumerate(structures[:max_structures]):
        output_path = output_dir / f"structure_{i:06d}.png"
        visualize_structure_2d(structure, output_path)
    
    print(f"Created gallery with {min(len(structures), max_structures)} structures in {output_dir}")
