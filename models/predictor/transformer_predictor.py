"""
Transformer-based property predictor for crystal structures.

Predicts material properties (formation energy, bandgap) from crystal structure features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Tuple


class PositionalEncoding(nn.Module):
    """Positional encoding for atomic positions."""
    
    def __init__(self, d_model: int, max_len: int = 100):
        """
        Initialize positional encoding.
        
        Args:
            d_model: Model dimension.
            max_len: Maximum sequence length.
        """
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model).
            
        Returns:
            Tensor with positional encoding added.
        """
        return x + self.pe[:, :x.size(1), :]


class TransformerPredictor(nn.Module):
    """Transformer model for predicting material properties."""
    
    def __init__(self,
                 num_elements: int = 118,
                 d_model: int = 256,
                 nhead: int = 8,
                 num_layers: int = 4,
                 dim_feedforward: int = 1024,
                 dropout: float = 0.1,
                 max_atoms: int = 20,
                 predict_formation_energy: bool = True,
                 predict_bandgap: bool = True,
                 use_lattice: bool = True):
        """
        Initialize transformer predictor.
        
        Args:
            num_elements: Number of chemical elements.
            d_model: Model dimension.
            nhead: Number of attention heads.
            num_layers: Number of transformer layers.
            dim_feedforward: Feedforward dimension.
            dropout: Dropout rate.
            max_atoms: Maximum atoms per unit cell.
            predict_formation_energy: Whether to predict formation energy.
            predict_bandgap: Whether to predict bandgap.
            use_lattice: Whether to use lattice parameters.
        """
        super().__init__()
        
        self.d_model = d_model
        self.max_atoms = max_atoms
        self.predict_formation_energy = predict_formation_energy
        self.predict_bandgap = predict_bandgap
        self.use_lattice = use_lattice
        
        # Atomic type embedding
        self.atomic_embedding = nn.Embedding(num_elements, d_model)
        
        # Coordinate projection (3D -> d_model)
        self.coord_projection = nn.Linear(3, d_model)
        
        # Lattice parameter projection (9 -> d_model)
        if use_lattice:
            self.lattice_projection = nn.Linear(9, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_len=max_atoms)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output heads
        self.output_dim = 0
        if predict_formation_energy:
            self.formation_energy_head = nn.Sequential(
                nn.Linear(d_model, dim_feedforward),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(dim_feedforward, 1)
            )
            self.output_dim += 1
        
        if predict_bandgap:
            self.bandgap_head = nn.Sequential(
                nn.Linear(d_model, dim_feedforward),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(dim_feedforward, 1)
            )
            self.output_dim += 1
        
        # Global pooling
        self.pool = nn.AdaptiveAvgPool1d(1)
    
    def forward(self, 
                atomic_types: torch.Tensor,
                coordinates: torch.Tensor,
                mask: torch.Tensor,
                lattice_parameters: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            atomic_types: One-hot atomic types, shape (batch, max_atoms, num_elements).
            coordinates: Fractional coordinates, shape (batch, max_atoms, 3).
            mask: Validity mask, shape (batch, max_atoms).
            lattice_parameters: Lattice parameters, shape (batch, 9).
            
        Returns:
            Dictionary with predictions.
        """
        batch_size = atomic_types.size(0)
        
        # Convert one-hot to indices for embedding
        atomic_indices = atomic_types.argmax(dim=-1)  # (batch, max_atoms)
        
        # Embed atomic types
        atomic_emb = self.atomic_embedding(atomic_indices)  # (batch, max_atoms, d_model)
        
        # Project coordinates
        coord_emb = self.coord_projection(coordinates)  # (batch, max_atoms, d_model)
        
        # Combine atomic and coordinate embeddings
        x = atomic_emb + coord_emb  # (batch, max_atoms, d_model)
        
        # Add lattice information if available
        if self.use_lattice and lattice_parameters is not None:
            lattice_emb = self.lattice_projection(lattice_parameters)  # (batch, d_model)
            # Broadcast and add to each atom
            lattice_emb = lattice_emb.unsqueeze(1).expand(-1, self.max_atoms, -1)
            x = x + lattice_emb
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Apply mask (set invalid positions to zero)
        mask_expanded = mask.unsqueeze(-1)  # (batch, max_atoms, 1)
        x = x * mask_expanded
        
        # Transformer encoding
        # Transpose for transformer (batch_first=True, but need seq_len first for attention mask)
        x = self.transformer(x, src_key_padding_mask=(1 - mask).bool())
        
        # Global pooling (mean over atoms, weighted by mask)
        mask_sum = mask.sum(dim=1, keepdim=True)  # (batch, 1)
        x_pooled = (x * mask_expanded).sum(dim=1) / (mask_sum + 1e-8)  # (batch, d_model)
        
        # Predict properties
        outputs = {}
        
        if self.predict_formation_energy:
            fe_pred = self.formation_energy_head(x_pooled)
            outputs["formation_energy"] = fe_pred.squeeze(-1)
        
        if self.predict_bandgap:
            bg_pred = self.bandgap_head(x_pooled)
            outputs["band_gap"] = bg_pred.squeeze(-1)
        
        return outputs
    
    def predict(self,
                atomic_types: torch.Tensor,
                coordinates: torch.Tensor,
                mask: torch.Tensor,
                lattice_parameters: Optional[torch.Tensor] = None) -> Dict[str, np.ndarray]:
        """
        Make predictions (inference mode).
        
        Args:
            atomic_types: One-hot atomic types.
            coordinates: Fractional coordinates.
            mask: Validity mask.
            lattice_parameters: Optional lattice parameters.
            
        Returns:
            Dictionary with numpy arrays of predictions.
        """
        self.eval()
        with torch.no_grad():
            outputs = self.forward(atomic_types, coordinates, mask, lattice_parameters)
            return {k: v.cpu().numpy() for k, v in outputs.items()}


class PropertyLoss(nn.Module):
    """Loss function for property prediction."""
    
    def __init__(self,
                 loss_type: str = "mae",
                 formation_energy_weight: float = 1.0,
                 bandgap_weight: float = 1.0,
                 sign_loss_weight: float = 0.0):
        """
        Initialize loss function.
        
        Args:
            loss_type: Type of loss ('mae' or 'rmse').
            formation_energy_weight: Weight for formation energy loss.
            bandgap_weight: Weight for bandgap loss.
            sign_loss_weight: Weight for sign-mismatch penalty (negative target -> pred should be negative).
        """
        super().__init__()
        
        self.loss_type = loss_type.lower()
        self.fe_weight = formation_energy_weight
        self.bg_weight = bandgap_weight
        self.sign_loss_weight = sign_loss_weight
        
        if self.loss_type == "mae":
            self.criterion = nn.L1Loss(reduction='mean')
        elif self.loss_type == "rmse":
            self.criterion = lambda pred, target: torch.sqrt(
                nn.MSELoss(reduction='mean')(pred, target)
            )
        else:
            raise ValueError(f"Unknown loss type: {loss_type}")
    
    def forward(self,
                predictions: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute loss.
        
        Args:
            predictions: Dictionary with predicted properties.
            targets: Dictionary with target properties.
            
        Returns:
            Total loss.
        """
        total_loss = 0.0
        
        if "formation_energy" in predictions and "formation_energy" in targets:
            pred_fe = predictions["formation_energy"]
            targ_fe = targets["formation_energy"]
            # Ensure shapes match
            if pred_fe.dim() == 1 and targ_fe.dim() == 2:
                pred_fe = pred_fe.unsqueeze(1)
            elif pred_fe.dim() == 2 and targ_fe.dim() == 1:
                targ_fe = targ_fe.unsqueeze(1)
            fe_loss = self.criterion(pred_fe, targ_fe)
            total_loss += self.fe_weight * fe_loss
            
            # Sign-mismatch penalty: push pred toward same sign as target (reduces predictor bias toward positive)
            if self.sign_loss_weight > 0:
                pred_squeeze = pred_fe.squeeze()
                targ_squeeze = targ_fe.squeeze()
                if pred_squeeze.dim() == 0:
                    pred_squeeze = pred_squeeze.unsqueeze(0)
                    targ_squeeze = targ_squeeze.unsqueeze(0)
                sign_penalty = torch.where(
                    targ_squeeze < 0,
                    F.relu(pred_squeeze),
                    F.relu(-pred_squeeze)
                ).mean()
                total_loss += self.sign_loss_weight * sign_penalty
        
        if "band_gap" in predictions and "band_gap" in targets:
            pred_bg = predictions["band_gap"]
            targ_bg = targets["band_gap"]
            # Ensure shapes match
            if pred_bg.dim() == 1 and targ_bg.dim() == 2:
                pred_bg = pred_bg.unsqueeze(1)
            elif pred_bg.dim() == 2 and targ_bg.dim() == 1:
                targ_bg = targ_bg.unsqueeze(1)
            bg_loss = self.criterion(pred_bg, targ_bg)
            total_loss += self.bg_weight * bg_loss
        
        return total_loss
