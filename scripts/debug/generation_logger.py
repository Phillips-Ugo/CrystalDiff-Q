"""
Comprehensive debug logging system for generation pipeline.

Logs property conditions, element distributions, refinement steps,
and guidance scales for debugging property conditioning issues.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from datetime import datetime


@dataclass
class RefinementStep:
    """Log entry for a single refinement step."""
    step: int
    timestamp: float
    property_condition: float
    normalized_property_condition: float
    predicted_property: Optional[float]
    target_property: float
    error: Optional[float]
    correction_factor: Optional[float]
    guidance_scale: float
    adaptive_guidance: float
    element_distribution: Optional[str]
    sampled_elements: Optional[List[int]]
    num_diffusion_steps: int
    use_gradient_guidance: bool
    gradient_guidance_weight: float


@dataclass
class GenerationTrace:
    """Complete trace of a generation run."""
    generation_id: str
    target_property: str
    target_value: float
    normalized_target: float
    num_atoms: int
    batch_size: int
    refinement_steps: List[RefinementStep]
    final_predicted_property: Optional[float]
    final_error: Optional[float]
    success: bool
    timestamp: str


class GenerationLogger:
    """Logger for generation debugging."""
    
    def __init__(self, output_dir: Optional[Path] = None):
        """
        Initialize logger.
        
        Args:
            output_dir: Directory to save logs. If None, uses current directory.
        """
        self.output_dir = output_dir or Path("debug_logs")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.current_trace: Optional[GenerationTrace] = None
        self.refinement_steps: List[RefinementStep] = []
        
    def start_generation(self,
                        target_property: str,
                        target_value: float,
                        normalized_target: float,
                        num_atoms: int,
                        batch_size: int) -> str:
        """
        Start logging a new generation run.
        
        Returns:
            Generation ID.
        """
        generation_id = f"gen_{int(time.time() * 1000)}"
        
        self.current_trace = GenerationTrace(
            generation_id=generation_id,
            target_property=target_property,
            target_value=target_value,
            normalized_target=normalized_target,
            num_atoms=num_atoms,
            batch_size=batch_size,
            refinement_steps=[],
            final_predicted_property=None,
            final_error=None,
            success=False,
            timestamp=datetime.now().isoformat()
        )
        self.refinement_steps = []
        
        return generation_id
    
    def log_refinement_step(self,
                           step: int,
                           property_condition: float,
                           normalized_property_condition: float,
                           predicted_property: Optional[float],
                           target_property: float,
                           error: Optional[float],
                           correction_factor: Optional[float],
                           guidance_scale: float,
                           adaptive_guidance: float,
                           element_distribution: Optional[str] = None,
                           sampled_elements: Optional[List[int]] = None,
                           num_diffusion_steps: int = 0,
                           use_gradient_guidance: bool = False,
                           gradient_guidance_weight: float = 0.0):
        """Log a refinement step."""
        if self.current_trace is None:
            return
        
        refinement_step = RefinementStep(
            step=step,
            timestamp=time.time(),
            property_condition=property_condition,
            normalized_property_condition=normalized_property_condition,
            predicted_property=predicted_property,
            target_property=target_property,
            error=error,
            correction_factor=correction_factor,
            guidance_scale=guidance_scale,
            adaptive_guidance=adaptive_guidance,
            element_distribution=element_distribution,
            sampled_elements=sampled_elements,
            num_diffusion_steps=num_diffusion_steps,
            use_gradient_guidance=use_gradient_guidance,
            gradient_guidance_weight=gradient_guidance_weight
        )
        
        self.refinement_steps.append(refinement_step)
        self.current_trace.refinement_steps.append(refinement_step)
    
    def end_generation(self,
                     final_predicted_property: Optional[float],
                     final_error: Optional[float],
                     success: bool = True):
        """End current generation and save log."""
        if self.current_trace is None:
            return
        
        self.current_trace.final_predicted_property = final_predicted_property
        self.current_trace.final_error = final_error
        self.current_trace.success = success
        
        # Save to JSON
        log_file = self.output_dir / f"{self.current_trace.generation_id}.json"
        with open(log_file, "w") as f:
            # Convert dataclass to dict, handling nested structures
            trace_dict = asdict(self.current_trace)
            json.dump(trace_dict, f, indent=2)
        
        # Reset for next generation
        self.current_trace = None
        self.refinement_steps = []
    
    def log_element_distribution(self,
                                 distribution_name: str,
                                 elements: List[int],
                                 probabilities: Optional[List[float]] = None):
        """Log element distribution information."""
        if self.current_trace is None:
            return
        
        # Store in metadata (could extend GenerationTrace if needed)
        metadata_file = self.output_dir / f"{self.current_trace.generation_id}_elements.json"
        data = {
            "distribution_name": distribution_name,
            "elements": elements,
            "probabilities": probabilities,
            "timestamp": datetime.now().isoformat()
        }
        with open(metadata_file, "w") as f:
            json.dump(data, f, indent=2)
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of current generation."""
        if self.current_trace is None:
            return {}
        
        return {
            "generation_id": self.current_trace.generation_id,
            "target_property": self.current_trace.target_property,
            "target_value": self.current_trace.target_value,
            "num_refinement_steps": len(self.current_trace.refinement_steps),
            "final_predicted": self.current_trace.final_predicted_property,
            "final_error": self.current_trace.final_error,
            "success": self.current_trace.success
        }
