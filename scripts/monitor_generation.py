"""
Real-time monitoring of generation quality.

Monitors property accuracy, element distributions, and performance metrics
during generation runs.
"""

import sys
from pathlib import Path
import json
import time
from typing import Dict, List, Any
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


class GenerationMonitor:
    """Monitor generation quality in real-time."""
    
    def __init__(self, output_file: Path = None):
        """Initialize monitor."""
        self.output_file = output_file or Path("debug_logs/generation_monitor.json")
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        
        self.metrics = {
            "start_time": datetime.now().isoformat(),
            "generations": [],
            "total_generated": 0,
            "successful": 0,
            "failed": 0
        }
    
    def log_generation(self,
                      target_property: str,
                      target_value: float,
                      predicted_value: float,
                      error: float,
                      success: bool,
                      generation_time: float):
        """Log a generation result."""
        self.metrics["total_generated"] += 1
        if success:
            self.metrics["successful"] += 1
        else:
            self.metrics["failed"] += 1
        
        generation_data = {
            "timestamp": datetime.now().isoformat(),
            "target_property": target_property,
            "target_value": target_value,
            "predicted_value": predicted_value,
            "error": error,
            "success": success,
            "generation_time": generation_time
        }
        
        self.metrics["generations"].append(generation_data)
        
        # Save periodically
        if len(self.metrics["generations"]) % 10 == 0:
            self.save()
    
    def save(self):
        """Save metrics to file."""
        self.metrics["end_time"] = datetime.now().isoformat()
        with open(self.output_file, "w") as f:
            json.dump(self.metrics, f, indent=2)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics."""
        if not self.metrics["generations"]:
            return {}
        
        errors = [g["error"] for g in self.metrics["generations"] if g["success"]]
        
        if not errors:
            return {"message": "No successful generations yet"}
        
        return {
            "total": self.metrics["total_generated"],
            "successful": self.metrics["successful"],
            "failed": self.metrics["failed"],
            "success_rate": self.metrics["successful"] / self.metrics["total_generated"],
            "mean_error": sum(errors) / len(errors),
            "min_error": min(errors),
            "max_error": max(errors)
        }
    
    def print_summary(self):
        """Print summary to console."""
        summary = self.get_summary()
        if not summary:
            print("No data to summarize")
            return
        
        print("=" * 70)
        print("GENERATION MONITOR SUMMARY")
        print("=" * 70)
        print(f"Total generations: {summary['total']}")
        print(f"Successful: {summary['successful']}")
        print(f"Failed: {summary['failed']}")
        print(f"Success rate: {summary['success_rate']*100:.1f}%")
        if 'mean_error' in summary:
            print(f"\nError Statistics:")
            print(f"  Mean: {summary['mean_error']:.4f}")
            print(f"  Min: {summary['min_error']:.4f}")
            print(f"  Max: {summary['max_error']:.4f}")


def main():
    """Main monitoring function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Monitor generation quality")
    parser.add_argument("--output", type=str, default="debug_logs/generation_monitor.json",
                       help="Output file for metrics")
    parser.add_argument("--watch", action="store_true",
                       help="Watch for new generation results")
    
    args = parser.parse_args()
    
    monitor = GenerationMonitor(Path(args.output))
    
    if args.watch:
        print("Monitoring generation... (Ctrl+C to stop)")
        try:
            while True:
                time.sleep(5)
                monitor.print_summary()
        except KeyboardInterrupt:
            print("\nStopping monitor...")
            monitor.save()
    else:
        # Load existing and print summary
        if monitor.output_file.exists():
            with open(monitor.output_file, "r") as f:
                data = json.load(f)
                monitor.metrics = data
        monitor.print_summary()


if __name__ == "__main__":
    main()
