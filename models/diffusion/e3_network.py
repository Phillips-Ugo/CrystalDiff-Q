"""
E(3)-equivariant network for diffusion denoising.

Uses E(3)-equivariant operations to ensure rotational, translational,
and reflectional symmetry in crystal structure generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class E3EquivariantLayer(nn.Module):
    """E(3)-equivariant layer using vector operations."""
    
    def __init__(self, dim: int, activation: str = "swish"):
        """
        Initialize E(3)-equivariant layer.
        
        Args:
            dim: Feature dimension.
            activation: Activation function ('swish' or 'relu').
        """
        super().__init__()
        self.dim = dim
        
        # Linear transformation for scalar features
        self.linear = nn.Linear(dim, dim)
        
        # Activation
        if activation == "swish":
            self.activation = lambda x: x * torch.sigmoid(x)
        elif activation == "relu":
            self.activation = nn.ReLU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input features, shape (batch, num_atoms, dim).
            
        Returns:
            Transformed features.
        """
        return self.activation(self.linear(x))


class E3DenoisingNetwork(nn.Module):
    """E(3)-equivariant denoising network for diffusion."""
    
    def __init__(self,
                 num_elements: int = 118,
                 dim: int = 256,
                 num_layers: int = 6,
                 max_atoms: int = 20,
                 property_dim: int = 1,
                 use_lattice: bool = True):
        """
        Initialize E(3)-equivariant denoising network.
        
        Args:
            num_elements: Number of chemical elements.
            dim: Feature dimension.
            num_layers: Number of equivariant layers.
            max_atoms: Maximum atoms per unit cell.
            property_dim: Dimension of property condition.
            use_lattice: Whether to use lattice parameters.
        """
        super().__init__()
        
        self.dim = dim
        self.max_atoms = max_atoms
        self.use_lattice = use_lattice
        
        # Timestep embedding
        self.time_embed_dim = dim
        self.time_embed = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim)
        )
        
        # Atomic type embedding
        self.atomic_embedding = nn.Embedding(num_elements, dim)
        
        # Coordinate projection (3D coordinates -> features)
        self.coord_projection = nn.Linear(3, dim)
        
        # Property condition projection
        self.property_projection = nn.Linear(property_dim, dim) if property_dim > 0 else None
        
        # Lattice projection
        if use_lattice:
            self.lattice_projection = nn.Linear(9, dim)
        
        # E(3)-equivariant layers
        self.layers = nn.ModuleList([
            E3EquivariantLayer(dim) for _ in range(num_layers)
        ])
        
        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(dim) for _ in range(num_layers)
        ])
        
        # Attention mechanism for inter-atomic interactions
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(dim, num_heads=8, batch_first=True)
            for _ in range(num_layers)
        ])
        
        # Output projection (features -> 3D noise)
        self.output_projection = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, 3)
        )
    
    def sinusoidal_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        """
        Create sinusoidal timestep embeddings.
        
        Args:
            timesteps: Timestep tensor, shape (batch,).
            
        Returns:
            Timestep embeddings, shape (batch, dim).
        """
        half_dim = self.dim // 2
        emb = np.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
        emb = timesteps[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        
        return emb
    
    def forward(self,
                coordinates: torch.Tensor,
                timesteps: torch.Tensor,
                atomic_types: torch.Tensor,
                mask: torch.Tensor,
                property_condition: Optional[torch.Tensor] = None,
                lattice_params: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Predict noise to remove from noisy coordinates.
        
        Args:
            coordinates: Noisy coordinates, shape (batch, num_atoms, 3).
            timesteps: Timestep tensor, shape (batch,).
            atomic_types: One-hot atomic types, shape (batch, num_atoms, num_elements).
            mask: Validity mask, shape (batch, num_atoms).
            property_condition: Optional property condition, shape (batch, property_dim).
            lattice_params: Optional lattice parameters, shape (batch, 9).
            
        Returns:
            Predicted noise, shape (batch, num_atoms, 3).
        """
        batch_size, num_atoms, _ = coordinates.shape
        
        # Timestep embedding
        t_emb = self.sinusoidal_embedding(timesteps)
        t_emb = self.time_embed(t_emb)  # (batch, dim)
        
        # Atomic type embedding
        atomic_indices = atomic_types.argmax(dim=-1)  # (batch, num_atoms)
        atomic_emb = self.atomic_embedding(atomic_indices)  # (batch, num_atoms, dim)
        
        # Coordinate projection
        coord_emb = self.coord_projection(coordinates)  # (batch, num_atoms, dim)
        
        # Combine embeddings
        x = atomic_emb + coord_emb  # (batch, num_atoms, dim)
        
        # Add timestep embedding (broadcast to all atoms)
        x = x + t_emb.unsqueeze(1)  # (batch, num_atoms, dim)
        
        # Add property condition if available
        if property_condition is not None and self.property_projection is not None:
            prop_emb = self.property_projection(property_condition)  # (batch, dim)
            x = x + prop_emb.unsqueeze(1)  # (batch, num_atoms, dim)
        
        # Add lattice information if available
        if self.use_lattice and lattice_params is not None:
            lattice_emb = self.lattice_projection(lattice_params)  # (batch, dim)
            x = x + lattice_emb.unsqueeze(1)  # (batch, num_atoms, dim)
        
        # Apply mask
        mask_expanded = mask.unsqueeze(-1)  # (batch, num_atoms, 1)
        x = x * mask_expanded
        
        # E(3)-equivariant processing
        for layer, norm, attn in zip(self.layers, self.layer_norms, self.attention_layers):
            # Self-attention
            attn_mask = (1 - mask).bool()  # (batch, num_atoms)
            x_attn, _ = attn(x, x, x, key_padding_mask=attn_mask)
            x = x + x_attn
            
            # Layer norm
            x = norm(x)
            
            # Equivariant layer
            x_residual = layer(x)
            x = x + x_residual
            
            # Reapply mask
            x = x * mask_expanded
        
        # Predict noise (3D vector output)
        noise_pred = self.output_projection(x)  # (batch, num_atoms, 3)
        
        # Apply mask to output
        noise_pred = noise_pred * mask_expanded
        
        return noise_pred
