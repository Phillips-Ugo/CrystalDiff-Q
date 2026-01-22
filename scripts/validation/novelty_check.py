"""
Novelty detection: compare generated structures against training data.
"""

import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from tqdm import tqdm


class NoveltyDetector:
    """Detect novel structures not present in training data."""
    
    def __init__(self, 
                 training_structures: Optional[List[Structure]] = None,
                 training_metadata_path: Optional[Path] = None,
                 similarity_threshold: float = 0.1):
        """
        Initialize novelty detector.
        
        Args:
            training_structures: List of training structures.
            training_metadata_path: Path to training metadata JSON (will load structures).
            similarity_threshold: Threshold for structure matching.
        """
        self.similarity_threshold = similarity_threshold
        self.structure_matcher = StructureMatcher()
        
        # Load training structures
        if training_structures is not None:
            self.training_structures = training_structures
        elif training_metadata_path is not None:
            self.training_structures = self._load_training_structures(training_metadata_path)
        else:
            self.training_structures = []
        
        print(f"Loaded {len(self.training_structures)} training structures for novelty detection.")
    
    def _load_training_structures(self, metadata_path: Path) -> List[Structure]:
        """Load training structures from metadata."""
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        
        structures = []
        base_dir = metadata_path.parent
        
        for entry in tqdm(metadata, desc="Loading training structures"):
            try:
                cif_path = base_dir / entry["cif_file"]
                if cif_path.exists():
                    structure = Structure.from_file(str(cif_path))
                    structures.append(structure)
            except Exception as e:
                print(f"Error loading structure: {e}")
                continue
        
        return structures
    
    def check_novelty(self, structure: Structure) -> Tuple[bool, Optional[Structure]]:
        """
        Check if structure is novel (not in training set).
        
        Args:
            structure: Structure to check.
            
        Returns:
            Tuple of (is_novel, matched_training_structure).
        """
        for train_struct in self.training_structures:
            try:
                if self.structure_matcher.fit(structure, train_struct):
                    return False, train_struct
            except:
                continue
        
        return True, None
    
    def check_composition_novelty(self, structure: Structure) -> bool:
        """
        Check if composition is novel.
        
        Args:
            structure: Structure to check.
            
        Returns:
            True if composition is novel.
        """
        composition = structure.composition
        
        for train_struct in self.training_structures:
            if composition.almost_equals(train_struct.composition, rtol=1e-5):
                return False
        
        return True
    
    def analyze_novelty(self, structures: List[Structure]) -> List[Dict]:
        """
        Analyze novelty for a list of structures.
        
        Args:
            structures: List of structures to analyze.
            
        Returns:
            List of novelty analysis results.
        """
        results = []
        
        for struct in tqdm(structures, desc="Analyzing novelty"):
            is_novel, matched = self.check_novelty(struct)
            is_composition_novel = self.check_composition_novelty(struct)
            
            result = {
                "structure": struct,
                "formula": struct.formula,
                "is_novel": is_novel,
                "is_composition_novel": is_composition_novel,
                "matched_training_structure": matched.formula if matched else None
            }
            results.append(result)
        
        return results
    
    def compute_novelty_rate(self, structures: List[Structure]) -> Dict:
        """
        Compute novelty statistics.
        
        Args:
            structures: List of structures to analyze.
            
        Returns:
            Dictionary with novelty statistics.
        """
        results = self.analyze_novelty(structures)
        
        total = len(results)
        novel_count = sum(1 for r in results if r["is_novel"])
        composition_novel_count = sum(1 for r in results if r["is_composition_novel"])
        
        stats = {
            "total_structures": total,
            "novel_structures": novel_count,
            "novelty_rate": novel_count / total if total > 0 else 0.0,
            "composition_novel_structures": composition_novel_count,
            "composition_novelty_rate": composition_novel_count / total if total > 0 else 0.0
        }
        
        return stats


def check_candidates_novelty(candidates_metadata_path: Path,
                            training_metadata_path: Path,
                            output_path: Optional[Path] = None) -> Dict:
    """
    Check novelty of generated candidates.
    
    Args:
        candidates_metadata_path: Path to candidates metadata JSON.
        training_metadata_path: Path to training metadata JSON.
        output_path: Optional path to save results.
        
    Returns:
        Dictionary with novelty analysis results.
    """
    # Load candidates
    with open(candidates_metadata_path, "r") as f:
        candidates = json.load(f)
    
    # Load candidate structures
    base_dir = candidates_metadata_path.parent
    candidate_structures = []
    candidate_info = []
    
    for candidate in candidates:
        cif_path = base_dir / candidate["cif_file"]
        if cif_path.exists():
            try:
                structure = Structure.from_file(str(cif_path))
                candidate_structures.append(structure)
                candidate_info.append(candidate)
            except Exception as e:
                print(f"Error loading candidate structure: {e}")
                continue
    
    # Initialize detector
    detector = NoveltyDetector(training_metadata_path=training_metadata_path)
    
    # Analyze novelty
    print(f"Analyzing novelty of {len(candidate_structures)} candidates...")
    novelty_results = detector.analyze_novelty(candidate_structures)
    
    # Compute statistics
    stats = detector.compute_novelty_rate(candidate_structures)
    
    # Combine with candidate info
    combined_results = []
    for result, info in zip(novelty_results, candidate_info):
        combined = {
            **info,
            "is_novel": result["is_novel"],
            "is_composition_novel": result["is_composition_novel"],
            "matched_training_structure": result["matched_training_structure"]
        }
        combined_results.append(combined)
    
    # Save results
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        results_dict = {
            "statistics": stats,
            "candidates": combined_results
        }
        
        with open(output_path, "w") as f:
            json.dump(results_dict, f, indent=2)
        
        print(f"Novelty analysis results saved to {output_path}")
    
    print(f"\nNovelty Statistics:")
    print(f"  Total structures: {stats['total_structures']}")
    print(f"  Novel structures: {stats['novel_structures']}")
    print(f"  Novelty rate: {stats['novelty_rate']:.2%}")
    print(f"  Composition novel: {stats['composition_novel_structures']}")
    print(f"  Composition novelty rate: {stats['composition_novelty_rate']:.2%}")
    
    return {"statistics": stats, "candidates": combined_results}


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Check novelty of generated candidates")
    parser.add_argument("--candidates-metadata", type=str, required=True,
                       help="Path to candidates metadata JSON")
    parser.add_argument("--training-metadata", type=str, required=True,
                       help="Path to training metadata JSON")
    parser.add_argument("--output", type=str, default="results/novelty_analysis.json",
                       help="Output path for results")
    
    args = parser.parse_args()
    
    check_candidates_novelty(
        Path(args.candidates_metadata),
        Path(args.training_metadata),
        Path(args.output)
    )
