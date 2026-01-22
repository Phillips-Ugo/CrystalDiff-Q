"""
Property-structure correlation analysis.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Optional
from pymatgen.core import Structure
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


class CorrelationAnalyzer:
    """Analyze correlations between structure and properties."""
    
    def __init__(self):
        """Initialize analyzer."""
        pass
    
    def extract_structure_features(self, structure: Structure) -> Dict:
        """
        Extract features from structure for correlation analysis.
        
        Args:
            structure: Pymatgen Structure object.
            
        Returns:
            Dictionary of features.
        """
        features = {
            "num_atoms": len(structure),
            "density": structure.density,
            "volume": structure.volume,
            "volume_per_atom": structure.volume / len(structure),
        }
        
        # Lattice parameters
        lattice = structure.lattice
        features["lattice_a"] = lattice.a
        features["lattice_b"] = lattice.b
        features["lattice_c"] = lattice.c
        features["lattice_alpha"] = lattice.alpha
        features["lattice_beta"] = lattice.beta
        features["lattice_gamma"] = lattice.gamma
        
        # Composition features
        composition = structure.composition
        features["num_elements"] = len(composition.elements)
        features["avg_atomic_number"] = np.mean([el.Z for el in composition.elements])
        
        return features
    
    def analyze_correlations(self, 
                           structures: List[Structure],
                           properties: List[Dict]) -> pd.DataFrame:
        """
        Analyze correlations between structure features and properties.
        
        Args:
            structures: List of structures.
            properties: List of property dictionaries.
            
        Returns:
            DataFrame with features and properties.
        """
        data = []
        
        for struct, props in zip(structures, properties):
            features = self.extract_structure_features(struct)
            combined = {**features, **props}
            data.append(combined)
        
        df = pd.DataFrame(data)
        return df
    
    def cluster_structures(self, 
                         df: pd.DataFrame,
                         n_clusters: int = 5,
                         feature_columns: Optional[List[str]] = None) -> np.ndarray:
        """
        Cluster structures based on features.
        
        Args:
            df: DataFrame with structure features.
            n_clusters: Number of clusters.
            feature_columns: Columns to use for clustering. If None, use all numeric columns.
            
        Returns:
            Cluster labels.
        """
        if feature_columns is None:
            feature_columns = [col for col in df.columns if df[col].dtype in [np.float64, np.int64]]
        
        X = df[feature_columns].values
        X_scaled = StandardScaler().fit_transform(X)
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        labels = kmeans.fit_predict(X_scaled)
        
        return labels
    
    def plot_correlations(self, 
                         df: pd.DataFrame,
                         property_column: str,
                         output_path: Optional[Path] = None):
        """
        Plot correlation matrix.
        
        Args:
            df: DataFrame with features and properties.
            property_column: Name of property column.
            output_path: Optional path to save figure.
        """
        # Select numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if property_column not in numeric_cols:
            print(f"Warning: {property_column} not found in numeric columns")
            return
        
        # Compute correlations
        corr_matrix = df[numeric_cols].corr()
        
        # Plot
        fig, ax = plt.subplots(figsize=(12, 10))
        im = ax.imshow(corr_matrix, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(numeric_cols)))
        ax.set_yticks(range(len(numeric_cols)))
        ax.set_xticklabels(numeric_cols, rotation=45, ha="right")
        ax.set_yticklabels(numeric_cols)
        
        # Add correlation values
        for i in range(len(numeric_cols)):
            for j in range(len(numeric_cols)):
                text = ax.text(j, i, f"{corr_matrix.iloc[i, j]:.2f}",
                             ha="center", va="center", color="black", fontsize=8)
        
        ax.set_title("Correlation Matrix")
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()


def analyze_candidates(candidates_metadata_path: Path,
                      output_dir: Path):
    """
    Analyze correlations for generated candidates.
    
    Args:
        candidates_metadata_path: Path to candidates metadata JSON.
        output_dir: Output directory for analysis results.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load candidates
    with open(candidates_metadata_path, "r") as f:
        candidates = json.load(f)
    
    # Load structures
    base_dir = candidates_metadata_path.parent
    structures = []
    properties_list = []
    
    for candidate in candidates:
        cif_path = base_dir / candidate["cif_file"]
        if cif_path.exists():
            try:
                structure = Structure.from_file(str(cif_path))
                structures.append(structure)
                properties_list.append(candidate.get("predictions", {}))
            except Exception as e:
                print(f"Error loading structure: {e}")
                continue
    
    # Analyze
    analyzer = CorrelationAnalyzer()
    df = analyzer.analyze_correlations(structures, properties_list)
    
    # Save DataFrame
    df.to_csv(output_dir / "correlation_data.csv", index=False)
    
    # Plot correlations
    if "formation_energy" in df.columns:
        analyzer.plot_correlations(df, "formation_energy", 
                                 output_dir / "correlation_matrix.png")
    
    # Cluster analysis
    if len(structures) > 5:
        labels = analyzer.cluster_structures(df, n_clusters=5)
        df["cluster"] = labels
        df.to_csv(output_dir / "clustered_data.csv", index=False)
    
    print(f"Analysis complete. Results saved to {output_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze structure-property correlations")
    parser.add_argument("--candidates-metadata", type=str, required=True,
                       help="Path to candidates metadata JSON")
    parser.add_argument("--output-dir", type=str, default="results/analysis",
                       help="Output directory")
    
    args = parser.parse_args()
    
    analyze_candidates(Path(args.candidates_metadata), Path(args.output_dir))
