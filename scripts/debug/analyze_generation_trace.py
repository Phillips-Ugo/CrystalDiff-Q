"""
Analyze generation trace logs.

Reads and analyzes debug logs from generation runs
to identify issues with property conditioning.
"""

import json
from pathlib import Path
from typing import List, Dict, Any
import numpy as np
import matplotlib.pyplot as plt


def load_trace(trace_file: Path) -> Dict[str, Any]:
    """Load a generation trace from JSON."""
    with open(trace_file, "r") as f:
        return json.load(f)


def analyze_trace(trace: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze a single generation trace."""
    analysis = {
        "generation_id": trace["generation_id"],
        "target_property": trace["target_property"],
        "target_value": trace["target_value"],
        "normalized_target": trace["normalized_target"],
        "final_predicted": trace["final_predicted_property"],
        "final_error": trace["final_error"],
        "success": trace["success"],
        "num_steps": len(trace["refinement_steps"]),
        "property_condition_trajectory": [],
        "predicted_property_trajectory": [],
        "error_trajectory": [],
        "guidance_scale_trajectory": [],
        "issues": []
    }
    
    # Analyze refinement steps
    for step in trace["refinement_steps"]:
        analysis["property_condition_trajectory"].append(
            step["normalized_property_condition"]
        )
        if step["predicted_property"] is not None:
            analysis["predicted_property_trajectory"].append(step["predicted_property"])
        else:
            analysis["predicted_property_trajectory"].append(None)
        
        if step["error"] is not None:
            analysis["error_trajectory"].append(step["error"])
        else:
            analysis["error_trajectory"].append(None)
        
        analysis["guidance_scale_trajectory"].append(step["adaptive_guidance"])
    
    # Identify issues
    if trace["final_error"] is not None and trace["final_error"] > 1.0:
        analysis["issues"].append(f"Large final error: {trace['final_error']:.4f}")
    
    if len(analysis["error_trajectory"]) > 1:
        errors = [e for e in analysis["error_trajectory"] if e is not None]
        if errors and errors[-1] > errors[0]:
            analysis["issues"].append("Error increased during refinement")
    
    if not trace["success"]:
        analysis["issues"].append("Generation failed")
    
    return analysis


def analyze_all_traces(log_dir: Path) -> List[Dict[str, Any]]:
    """Analyze all traces in a directory."""
    analyses = []
    
    for trace_file in log_dir.glob("gen_*.json"):
        try:
            trace = load_trace(trace_file)
            analysis = analyze_trace(trace)
            analyses.append(analysis)
        except Exception as e:
            print(f"Error analyzing {trace_file}: {e}")
    
    return analyses


def generate_report(analyses: List[Dict[str, Any]], output_file: Path):
    """Generate analysis report."""
    if not analyses:
        print("No traces to analyze")
        return
    
    print("=" * 70)
    print("GENERATION TRACE ANALYSIS REPORT")
    print("=" * 70)
    
    print(f"\nTotal traces analyzed: {len(analyses)}")
    
    # Statistics
    errors = [a["final_error"] for a in analyses if a["final_error"] is not None]
    if errors:
        print(f"\nError Statistics:")
        print(f"  Mean: {np.mean(errors):.4f}")
        print(f"  Median: {np.median(errors):.4f}")
        print(f"  Min: {np.min(errors):.4f}")
        print(f"  Max: {np.max(errors):.4f}")
        print(f"  Std: {np.std(errors):.4f}")
    
    successes = sum(1 for a in analyses if a["success"])
    print(f"\nSuccess rate: {successes}/{len(analyses)} ({100*successes/len(analyses):.1f}%)")
    
    # Common issues
    all_issues = []
    for a in analyses:
        all_issues.extend(a["issues"])
    
    if all_issues:
        from collections import Counter
        issue_counts = Counter(all_issues)
        print(f"\nCommon Issues:")
        for issue, count in issue_counts.most_common():
            print(f"  {issue}: {count} occurrences")
    
    # Save detailed report
    report = {
        "summary": {
            "total_traces": len(analyses),
            "success_rate": successes / len(analyses) if analyses else 0,
            "mean_error": np.mean(errors) if errors else None,
            "median_error": np.median(errors) if errors else None
        },
        "analyses": analyses
    }
    
    with open(output_file, "w") as f:
        json.dump(report, f, indent=2)
    
    print(f"\nDetailed report saved to {output_file}")


def main():
    """Main analysis function."""
    log_dir = Path("debug_logs")
    
    if not log_dir.exists():
        print(f"ERROR: Log directory not found: {log_dir}")
        return
    
    analyses = analyze_all_traces(log_dir)
    
    if not analyses:
        print("No trace files found")
        return
    
    output_file = log_dir / "analysis_report.json"
    generate_report(analyses, output_file)


if __name__ == "__main__":
    main()
