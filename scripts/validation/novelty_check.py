"""
Novelty detection: compare generated structures against training data.
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict

from pymatgen.core import Structure

try:
    from pymatgen.core.structure_matcher import StructureMatcher
except ImportError:
    from pymatgen.analysis.structure_matcher import StructureMatcher
from tqdm import tqdm


def _norm_cif_rel(path_str: str) -> Path:
    """Normalize metadata cif paths (Windows backslashes vs POSIX)."""
    return Path(path_str.replace("\\", "/"))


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

        # Index training by reduced formula: StructureMatcher is only needed vs same composition
        self._train_by_reduced: Dict[str, List[Structure]] = defaultdict(list)
        for s in self.training_structures:
            self._train_by_reduced[s.composition.reduced_formula].append(s)
        self._train_reduced_set = frozenset(self._train_by_reduced.keys())
        
        print(f"Loaded {len(self.training_structures)} training structures for novelty detection "
              f"({len(self._train_reduced_set)} distinct reduced formulas).")
    
    def _load_training_structures(self, metadata_path: Path) -> List[Structure]:
        """Load training structures from metadata."""
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        
        structures = []
        base_dir = metadata_path.parent
        
        for entry in tqdm(metadata, desc="Loading training structures"):
            try:
                cif_path = base_dir / _norm_cif_rel(entry["cif_file"])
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
        red = structure.composition.reduced_formula
        for train_struct in self._train_by_reduced.get(red, ()):
            try:
                if self.structure_matcher.fit(structure, train_struct):
                    return False, train_struct
            except Exception:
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
        return structure.composition.reduced_formula not in self._train_reduced_set
    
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
        return self._stats_from_results(results)

    @staticmethod
    def _stats_from_results(results: List[Dict]) -> Dict:
        total = len(results)
        novel_count = sum(1 for r in results if r["is_novel"])
        composition_novel_count = sum(1 for r in results if r["is_composition_novel"])
        return {
            "total_structures": total,
            "novel_structures": novel_count,
            "novelty_rate": novel_count / total if total > 0 else 0.0,
            "composition_novel_structures": composition_novel_count,
            "composition_novelty_rate": composition_novel_count / total if total > 0 else 0.0,
        }


def check_candidates_novelty(
    candidates_metadata_paths: List[Path],
    training_metadata_path: Path,
    output_path: Optional[Path] = None,
    max_candidates: Optional[int] = None,
    random_seed: int = 42,
) -> Dict:
    """
    Check novelty of generated candidates.
    
    Args:
        candidates_metadata_paths: One or more candidates_metadata.json paths (e.g. per target folder).
        training_metadata_path: Path to training metadata JSON.
        output_path: Optional path to save results.
        max_candidates: If set, randomly subsample this many structures (for quick tests).
        random_seed: Seed for subsampling.
        
    Returns:
        Dictionary with novelty analysis results.
    """
    candidate_structures: List[Structure] = []
    candidate_info: List[Dict] = []

    for candidates_metadata_path in candidates_metadata_paths:
        with open(candidates_metadata_path, "r") as f:
            candidates = json.load(f)
        base_dir = candidates_metadata_path.parent
        for candidate in candidates:
            cif_path = base_dir / _norm_cif_rel(candidate["cif_file"])
            if cif_path.exists():
                try:
                    structure = Structure.from_file(str(cif_path))
                    candidate_structures.append(structure)
                    candidate_info.append(candidate)
                except Exception as e:
                    print(f"Error loading candidate structure: {e}")
                    continue

    if max_candidates is not None and len(candidate_structures) > max_candidates:
        rng = random.Random(random_seed)
        idx = list(range(len(candidate_structures)))
        rng.shuffle(idx)
        selected = idx[:max_candidates]
        candidate_structures = [candidate_structures[i] for i in selected]
        candidate_info = [candidate_info[i] for i in selected]
        print(f"Subsampled to {len(candidate_structures)} candidates (seed={random_seed}).")

    if not candidate_structures:
        print(
            "ERROR: No candidate CIFs loaded. Each cif_file in metadata must exist next to that "
            "candidates_metadata.json (e.g. generated_v11_*/cif_files/*.cif)."
        )
        empty_stats = {
            "total_structures": 0,
            "novel_structures": 0,
            "novelty_rate": 0.0,
            "composition_novel_structures": 0,
            "composition_novelty_rate": 0.0,
        }
        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "statistics": empty_stats,
                "candidates": [],
                "meta": {
                    "training_metadata": str(training_metadata_path),
                    "candidates_sources": [str(p) for p in candidates_metadata_paths],
                    "max_candidates": max_candidates,
                    "random_seed": random_seed,
                    "error": "zero_structures_loaded",
                },
            }
            output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"Wrote diagnostic JSON to {output_path}")
        return {"statistics": empty_stats, "candidates": []}

    # Initialize detector
    detector = NoveltyDetector(training_metadata_path=training_metadata_path)
    
    # Analyze novelty (single pass; do not call compute_novelty_rate which would re-run matching)
    print(f"Analyzing structural novelty of {len(candidate_structures)} candidates...")
    novelty_results = detector.analyze_novelty(candidate_structures)
    stats = detector._stats_from_results(novelty_results)
    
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
            "candidates": combined_results,
            "meta": {
                "training_metadata": str(training_metadata_path),
                "candidates_sources": [str(p) for p in candidates_metadata_paths],
                "max_candidates": max_candidates,
                "random_seed": random_seed,
            },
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
    
    parser = argparse.ArgumentParser(
        description="Structural novelty: StructureMatcher vs training CIFs (same reduced formula only)."
    )
    parser.add_argument(
        "--candidates-metadata",
        type=str,
        nargs="+",
        required=True,
        help="Path(s) to candidates_metadata.json (e.g. all results/generated_v11_*/candidates_metadata.json)",
    )
    parser.add_argument("--training-metadata", type=str, required=True,
                       help="Path to train_metadata.json")
    parser.add_argument("--output", type=str, default="results/structural_novelty_v11.json",
                       help="Output path for results")
    parser.add_argument("--max-candidates", type=int, default=None,
                       help="Randomly subsample N candidates for a faster trial run")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for subsampling")
    
    args = parser.parse_args()
    
    check_candidates_novelty(
        [Path(p) for p in args.candidates_metadata],
        Path(args.training_metadata),
        Path(args.output),
        max_candidates=args.max_candidates,
        random_seed=args.seed,
    )
