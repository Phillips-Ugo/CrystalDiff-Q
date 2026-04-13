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
        # Index on CPU (schedule is CPU), then move result to t's device (works with CUDA/DirectML)
        t_cpu = t.cpu()
        sqrt_alphas = self.sqrt_alphas_cumprod[t_cpu].to(t.device)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t_cpu].to(t.device)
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
                 lattice_params: Optional[torch.Tensor] = None,
                 guidance_scale: float = 1.0) -> torch.Tensor:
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
        # Classifier-free guidance: predict with and without condition
        if property_condition is not None and guidance_scale > 1.0:
            # Conditional prediction
            noise_cond = model(xt, t, atomic_types, mask, property_condition, lattice_params)
            # Unconditional prediction (no property condition)
            noise_uncond = model(xt, t, atomic_types, mask, None, lattice_params)
            
            # Check for NaN/Inf
            if torch.isnan(noise_cond).any() or torch.isinf(noise_cond).any():
                # Log warning if debugging
                if hasattr(model, '_debug_mode') and model._debug_mode:
                    print(f"Warning: NaN/Inf in conditional noise prediction")
                noise_cond = torch.where(
                    torch.isnan(noise_cond) | torch.isinf(noise_cond),
                    noise_uncond,
                    noise_cond
                )
            if torch.isnan(noise_uncond).any() or torch.isinf(noise_uncond).any():
                if hasattr(model, '_debug_mode') and model._debug_mode:
                    print(f"Warning: NaN/Inf in unconditional noise prediction")
                noise_uncond = torch.where(
                    torch.isnan(noise_uncond) | torch.isinf(noise_uncond),
                    torch.zeros_like(noise_uncond),
                    noise_uncond
                )
            
            # Classifier-free guidance: guided = uncond + scale * (cond - uncond)
            # Verify guidance scale is reasonable (not causing instability)
            if guidance_scale > 50.0:
                if hasattr(model, '_debug_mode') and model._debug_mode:
                    print(f"Warning: Very high guidance scale {guidance_scale}, clamping to 50.0")
                guidance_scale = min(guidance_scale, 50.0)
            
            predicted_noise = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
        else:
            # Standard prediction
            predicted_noise = model(
                xt, t, atomic_types, mask, property_condition, lattice_params
            )
            
            # Check for NaN/Inf in predicted noise
            if torch.isnan(predicted_noise).any() or torch.isinf(predicted_noise).any():
                # Replace with zeros if NaN/Inf
                predicted_noise = torch.where(
                    torch.isnan(predicted_noise) | torch.isinf(predicted_noise),
                    torch.zeros_like(predicted_noise),
                    predicted_noise
                )
        
        # Get noise schedule parameters
        sqrt_alphas, sqrt_one_minus = self.noise_schedule.get_noise_level(t)
        sqrt_alphas = sqrt_alphas.view(-1, 1, 1)
        sqrt_one_minus = sqrt_one_minus.view(-1, 1, 1)
        
        # Compute x0 prediction with numerical stability
        denominator = sqrt_alphas + 1e-8
        x0_pred = (xt - sqrt_one_minus * predicted_noise) / denominator
        
        # Check for NaN/Inf in x0_pred
        if torch.isnan(x0_pred).any() or torch.isinf(x0_pred).any():
            # Fallback: use xt if prediction is invalid
            x0_pred = torch.where(
                torch.isnan(x0_pred) | torch.isinf(x0_pred),
                xt,
                x0_pred
            )
        
        # Get beta for current timestep (index on CPU, then move to xt device for CUDA/DirectML)
        t_clamped = torch.clamp(t, 0, len(self.noise_schedule.betas) - 1)
        t_clamped_cpu = t_clamped.cpu()
        beta = self.noise_schedule.betas[t_clamped_cpu].to(xt.device).view(-1, 1, 1)
        alpha = self.noise_schedule.alphas[t_clamped_cpu].to(xt.device).view(-1, 1, 1)
        alphas_cumprod_t = self.noise_schedule.alphas_cumprod[t_clamped_cpu].to(xt.device).view(-1, 1, 1)
        
        # Sample from posterior using correct DDPM formula:
        # mu = (sqrt(alpha_bar_{t-1}) * beta_t / (1 - alpha_bar_t)) * x0_pred
        #    + (sqrt(alpha_t) * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)) * xt
        if t.min() > 0:
            t_prev = torch.clamp(t - 1, 0, len(self.noise_schedule.alphas_cumprod) - 1)
            alphas_cumprod_t_prev = self.noise_schedule.alphas_cumprod[t_prev.cpu()].to(xt.device).view(-1, 1, 1)
            
            posterior_variance = beta * (1.0 - alphas_cumprod_t_prev) / (1.0 - alphas_cumprod_t + 1e-8)
            posterior_variance = torch.clamp(posterior_variance, min=1e-20, max=1.0)
            noise = torch.randn_like(xt)
            
            denom = (1.0 - alphas_cumprod_t + 1e-8)
            coeff1 = torch.sqrt(alphas_cumprod_t_prev) * beta / denom
            coeff2 = torch.sqrt(alpha) * (1.0 - alphas_cumprod_t_prev) / denom
            coeff1 = torch.clamp(coeff1, min=-10.0, max=10.0)
            coeff2 = torch.clamp(coeff2, min=-10.0, max=10.0)
            xt_prev = coeff1 * x0_pred + coeff2 * xt + torch.sqrt(posterior_variance) * noise
            
            if torch.isnan(xt_prev).any() or torch.isinf(xt_prev).any():
                xt_prev = torch.where(
                    torch.isnan(xt_prev) | torch.isinf(xt_prev),
                    x0_pred,
                    xt_prev
                )
        else:
            xt_prev = x0_pred
        
        return xt_prev

    def p_sample_deterministic(self,
                               model: nn.Module,
                               xt: torch.Tensor,
                               t: torch.Tensor,
                               atomic_types: torch.Tensor,
                               mask: torch.Tensor,
                               property_condition: Optional[torch.Tensor] = None,
                               lattice_params: Optional[torch.Tensor] = None,
                               guidance_scale: float = 1.0) -> torch.Tensor:
        """
        One deterministic (DDIM-style) reverse step for backprop-through-sampling.
        xt_prev = sqrt(alpha_{t-1}) * x0_pred + sqrt(1-alpha_{t-1}) * pred_noise.
        """
        # Predict noise (same as p_sample, with optional CFG)
        if property_condition is not None and guidance_scale > 1.0:
            noise_cond = model(xt, t, atomic_types, mask, property_condition, lattice_params)
            noise_uncond = model(xt, t, atomic_types, mask, None, lattice_params)
            predicted_noise = noise_uncond + guidance_scale * (noise_cond - noise_uncond)
        else:
            predicted_noise = model(xt, t, atomic_types, mask, property_condition, lattice_params)

        sqrt_alphas, sqrt_one_minus = self.noise_schedule.get_noise_level(t)
        sqrt_alphas = sqrt_alphas.view(-1, 1, 1)
        sqrt_one_minus = sqrt_one_minus.view(-1, 1, 1)
        x0_pred = (xt - sqrt_one_minus * predicted_noise) / (sqrt_alphas + 1e-8)

        # t_prev = t - 1
        t_prev = torch.clamp(t - 1, 0, self.noise_schedule.num_steps - 1)
        sqrt_alpha_prev, sqrt_one_minus_prev = self.noise_schedule.get_noise_level(t_prev)
        sqrt_alpha_prev = sqrt_alpha_prev.view(-1, 1, 1)
        sqrt_one_minus_prev = sqrt_one_minus_prev.view(-1, 1, 1)
        xt_prev = sqrt_alpha_prev * x0_pred + sqrt_one_minus_prev * predicted_noise

        mask_expanded = mask.unsqueeze(-1)
        xt_prev = xt_prev * mask_expanded
        return xt_prev

    def sample(self,
               model: nn.Module,
               shape: Tuple[int, int],
               atomic_types: torch.Tensor,
               mask: torch.Tensor,
               property_condition: Optional[torch.Tensor] = None,
               lattice_params: Optional[torch.Tensor] = None,
               num_steps: Optional[int] = None,
               guidance_scale: float = 1.0,
               predictor_model: Optional[nn.Module] = None,
               target_property: Optional[str] = None,
               target_value: Optional[float] = None,
               target_value_normalized: Optional[float] = None,
               predictor_guidance_weight: float = 0.0,
               init_xt: Optional[torch.Tensor] = None,
               start_step_fraction: float = 1.0) -> torch.Tensor:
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
        
        mask_expanded = mask.unsqueeze(-1)
        num_steps = num_steps or self.noise_schedule.num_steps
        
        # Allow starting from a previous generation (for refinement)
        if init_xt is not None and start_step_fraction < 1.0:
            start_t = int(num_steps * start_step_fraction)
            t_tensor = torch.tensor([start_t], device=device).expand(batch_size)
            noise = torch.randn(batch_size, num_atoms, 3, device=device) * mask_expanded
            xt = self.q_sample(init_xt, t_tensor, noise)
        else:
            xt = torch.randn(batch_size, num_atoms, 3, device=device)
            start_t = num_steps
        
        xt = xt * mask_expanded
        timesteps = torch.arange(start_t - 1, -1, -1, device=device)
        
        # Use predictor guidance at key timesteps (later steps where structure is more defined)
        # For negative targets use last 50% of steps so gradient has more impact; else last 20%
        use_negative_guidance = target_value_normalized is not None and target_value_normalized < 0
        predictor_guidance_start = int(num_steps * 0.5) if use_negative_guidance else int(num_steps * 0.8)
        predictor_guidance_step_interval = max(1, num_steps // 100) if use_negative_guidance else max(1, num_steps // 50)
        
        for t_val in timesteps:
            t = t_val.repeat(batch_size)
            xt = self.p_sample(
                model, xt, t, atomic_types, mask,
                property_condition, lattice_params, guidance_scale
            )
            xt = xt * mask_expanded
            # Gradient-based predictor guidance at key timesteps
            # Compute gradients of property prediction w.r.t. coordinates to guide diffusion
            # Only apply every Nth step to reduce computation cost
            if (predictor_model is not None and 
                target_property is not None and 
                target_value is not None and
                predictor_guidance_weight > 0 and
                t_val.item() <= predictor_guidance_start and
                t_val.item() % predictor_guidance_step_interval == 0):
                try:
                    # Enable gradients for coordinate optimization
                    xt_requires_grad = xt.clone().requires_grad_(True)
                    
                    # Clamp to [0,1] fractional space for predictor
                    xt_normalized = torch.clamp(xt_requires_grad, 0.0, 1.0)
                    
                    # Predict property with gradients enabled
                    pred = predictor_model(atomic_types, xt_normalized, mask, lattice_params)
                    if target_property in pred:
                        predicted_prop = pred[target_property]
                        # Use normalized target so gradient is in same space as predictor output
                        target_for_guidance = target_value_normalized if target_value_normalized is not None else target_value
                        error = predicted_prop - target_for_guidance
                        
                        # Compute gradient of property w.r.t. coordinates
                        # We want to minimize (predicted - target)^2 (both in normalized space when target_value_normalized set)
                        loss = (predicted_prop - target_for_guidance) ** 2
                        loss = loss.sum()  # Sum over batch
                        
                        # Backward pass to get gradients
                        grad = torch.autograd.grad(loss, xt_requires_grad, retain_graph=False, create_graph=False)[0]
                        
                        # Check for NaN/Inf in gradients
                        if torch.isnan(grad).any() or torch.isinf(grad).any():
                            # Log if debugging
                            if hasattr(predictor_model, '_debug_mode') and predictor_model._debug_mode:
                                print(f"Warning: NaN/Inf in gradient at step {t_val.item()}")
                            grad = torch.where(
                                torch.isnan(grad) | torch.isinf(grad),
                                torch.zeros_like(grad),
                                grad
                            )
                        
                        # Scale gradient by guidance weight and timestep
                        step_factor = 1.0 - (t_val.float() / num_steps)  # 1.0 at end, 0.0 at start
                        base_scale = 0.01
                        # Much stronger gradient for negative target (predictor bias toward positive)
                        if target_value_normalized is not None and target_value_normalized < 0:
                            base_scale = 0.05
                        gradient_scale = predictor_guidance_weight * step_factor * base_scale
                        
                        # Normalize gradient to prevent extreme updates
                        grad_norm = torch.norm(grad.view(batch_size, -1), dim=1, keepdim=True).unsqueeze(-1) + 1e-8
                        grad_normalized = grad / grad_norm
                        
                        # Standard gradient descent: subtract gradient of (pred - target)^2 w.r.t. coords
                        xt = xt - gradient_scale * grad_normalized * mask_expanded
                        
                        # Clamp to prevent extreme values
                        xt = torch.clamp(xt, -5.0, 5.0)
                        
                        # Verify property improved (optional debugging)
                        if hasattr(predictor_model, '_debug_mode') and predictor_model._debug_mode and t_val.item() % 100 == 0:
                            with torch.no_grad():
                                xt_test = torch.clamp(xt, 0.0, 1.0)
                                pred_test = predictor_model(atomic_types, xt_test, mask, lattice_params)
                                if target_property in pred_test:
                                    tgt = target_value_normalized if target_value_normalized is not None else target_value
                                    new_error = abs(pred_test[target_property].item() - tgt)
                                    print(f"  Gradient step {t_val.item()}: error={new_error:.4f} "
                                          f"(was {error.item():.4f})")
                except Exception:
                    # If gradient guidance fails, continue without it
                    pass
            
            # Replace only the NaN/Inf values, not the entire batch
            if torch.isnan(xt).any() or torch.isinf(xt).any():
                xt = torch.where(
                    torch.isnan(xt) | torch.isinf(xt),
                    torch.randn_like(xt) * 0.1,
                    xt
                )
            
            # Reapply mask
            xt = xt * mask_expanded
            
        
        return xt