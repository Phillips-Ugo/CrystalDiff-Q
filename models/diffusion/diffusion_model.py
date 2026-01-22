"""
Diffusion model framework for crystal structure generation.

Implements forward and reverse diffusion processes with E(3) equivariance.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, Optional, Tuple


class NoiseSchedule:
    """Noise schedule for diffusion process."""
    
    def __init__(self, schedule_type: str = "cosine", num_steps: int = 1000):
        """
        Initialize noise schedule.
        
        Args:
            schedule_type: Type of schedule ('linear' or 'cosine').
            num_steps: Number of diffusion steps.
        """
        self.schedule_type = schedule_type
        self.num_steps = num_steps
        
        if schedule_type == "linear":
            self.betas = torch.linspace(0.0001, 0.02, num_steps)
        elif schedule_type == "cosine":
            # Cosine schedule from Improved DDPM
            s = 0.008
            steps = torch.arange(num_steps + 1, dtype=torch.float32)
            alphas_cumprod = torch.cos(((steps / num_steps) + s) / (1 + s) * np.pi / 2) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
            self.betas = torch.clamp(betas, 0.0001, 0.9999)
        else:
            raise ValueError(f"Unknown schedule type: {schedule_type}")
        
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
    
    def get_noise_level(self, t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get noise level for timestep t.
        
        Args:
            t: Timestep tensor (batch_size,).
            
        Returns:
            Tuple of (sqrt_alphas_cumprod, sqrt_one_minus_alphas_cumprod).
        """
        sqrt_alphas = self.sqrt_alphas_cumprod[t].to(t.device)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].to(t.device)
        return sqrt_alphas, sqrt_one_minus
    
    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Sample random timesteps."""
        return torch.randint(0, self.num_steps, (batch_size,), device=device)


class DiffusionProcess:
    """Diffusion process for crystal structures."""
    
    def __init__(self, noise_schedule: NoiseSchedule):
        """
        Initialize diffusion process.
        
        Args:
            noise_schedule: Noise schedule object.
        """
        self.noise_schedule = noise_schedule
    
    def q_sample(self,
                 x0: torch.Tensor,
                 t: torch.Tensor,
                 noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward diffusion: add noise to structure.
        
        Args:
            x0: Initial structure coordinates, shape (batch, num_atoms, 3).
            t: Timestep tensor, shape (batch,).
            noise: Optional noise tensor. If None, sample new noise.
            
        Returns:
            Noisy structure coordinates.
        """
        if noise is None:
            noise = torch.randn_like(x0)
        
        sqrt_alphas, sqrt_one_minus = self.noise_schedule.get_noise_level(t)
        
        # Reshape for broadcasting
        sqrt_alphas = sqrt_alphas.view(-1, 1, 1)
        sqrt_one_minus = sqrt_one_minus.view(-1, 1, 1)
        
        # Add noise (E(3) equivariant: noise is added to coordinates)
        xt = sqrt_alphas * x0 + sqrt_one_minus * noise
        
        return xt
    
    def p_sample(self,
                 model: nn.Module,
                 xt: torch.Tensor,
                 t: torch.Tensor,
                 atomic_types: torch.Tensor,
                 mask: torch.Tensor,
                 property_condition: Optional[torch.Tensor] = None,
                 lattice_params: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Reverse diffusion: denoise structure.
        
        Args:
            model: Denoising model.
            xt: Noisy structure coordinates, shape (batch, num_atoms, 3).
            t: Timestep tensor, shape (batch,).
            atomic_types: Atomic types, shape (batch, num_atoms, num_elements).
            mask: Validity mask, shape (batch, num_atoms).
            property_condition: Optional property condition, shape (batch, property_dim).
            lattice_params: Optional lattice parameters, shape (batch, 9).
            
        Returns:
            Denoised structure coordinates.
        """
        # Predict noise
        predicted_noise = model(
            xt, t, atomic_types, mask, property_condition, lattice_params
        )
        
        # Get noise schedule parameters
        sqrt_alphas, sqrt_one_minus = self.noise_schedule.get_noise_level(t)
        sqrt_alphas = sqrt_alphas.view(-1, 1, 1)
        sqrt_one_minus = sqrt_one_minus.view(-1, 1, 1)
        
        # Compute x0 prediction
        x0_pred = (xt - sqrt_one_minus * predicted_noise) / (sqrt_alphas + 1e-8)
        
        # Get beta for current timestep
        beta = self.noise_schedule.betas[t].to(xt.device).view(-1, 1, 1)
        alpha = self.noise_schedule.alphas[t].to(xt.device).view(-1, 1, 1)
        
        # Sample from posterior
        if t.min() > 0:
            # Add noise for next step
            posterior_variance = beta * (1.0 - self.noise_schedule.alphas_cumprod[t - 1].to(xt.device)) / \
                                (1.0 - self.noise_schedule.alphas_cumprod[t].to(xt.device))
            posterior_variance = posterior_variance.view(-1, 1, 1)
            noise = torch.randn_like(xt)
            xt_prev = torch.sqrt(alpha) * beta / (1.0 - self.noise_schedule.alphas_cumprod[t].to(xt.device).view(-1, 1, 1)) * x0_pred + \
                     torch.sqrt(posterior_variance) * noise
        else:
            xt_prev = x0_pred
        
        return xt_prev
    
    def sample(self,
               model: nn.Module,
               shape: Tuple[int, int],
               atomic_types: torch.Tensor,
               mask: torch.Tensor,
               property_condition: Optional[torch.Tensor] = None,
               lattice_params: Optional[torch.Tensor] = None,
               num_steps: Optional[int] = None) -> torch.Tensor:
        """
        Sample structure from noise.
        
        Args:
            model: Denoising model.
            shape: Shape of structure (batch_size, num_atoms).
            atomic_types: Atomic types, shape (batch, num_atoms, num_elements).
            mask: Validity mask, shape (batch, num_atoms).
            property_condition: Optional property condition.
            lattice_params: Optional lattice parameters.
            num_steps: Number of sampling steps. If None, use all steps.
            
        Returns:
            Generated structure coordinates.
        """
        batch_size, num_atoms = shape
        device = atomic_types.device
        
        # Start from pure noise
        xt = torch.randn(batch_size, num_atoms, 3, device=device)
        
        # Apply mask (zero out invalid positions)
        mask_expanded = mask.unsqueeze(-1)
        xt = xt * mask_expanded
        
        # Reverse diffusion
        num_steps = num_steps or self.noise_schedule.num_steps
        timesteps = torch.arange(num_steps - 1, -1, -1, device=device)
        
        for t_val in timesteps:
            t = t_val.repeat(batch_size)
            xt = self.p_sample(
                model, xt, t, atomic_types, mask,
                property_condition, lattice_params
            )
            # Reapply mask
            xt = xt * mask_expanded
        
        return xt
