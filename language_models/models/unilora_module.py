# coding=utf-8
"""
Uni-LoRA Module for Black-Box Optimization

This module implements the Uni-LoRA mechanism where each LoRA adapter
uses a low-dimensional vector (theta_d) and constructs A, B matrices
through index-based lookup.

Key difference from original Uni-LoRA:
- Original: Global shared theta_d across all layers
- Ours: Per-module theta_d (similar to DeepBBT's per-layer optimization)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, List


class UniLoRAModule(nn.Module):
    """
    Uni-LoRA module that constructs LoRA matrices A and B through index lookup.
    
    For a linear layer W of shape [out_dim, in_dim]:
    - A: [in_dim, r] (down projection)
    - B: [r, out_dim] (up projection)  
    - ΔW = B @ A (stored as [out_dim, in_dim])
    - output = x @ W^T + x @ A @ B^T = x @ W^T + x @ (ΔW)^T
    
    Args:
        in_dim: Input dimension of the original linear layer
        out_dim: Output dimension of the original linear layer
        r: LoRA rank
        intrinsic_dim: Dimension of the low-dimensional vector theta_d
        seed: Random seed for index generation (ensures reproducibility)
    """
    
    def __init__(
        self, 
        in_dim: int, 
        out_dim: int, 
        r: int = 4, 
        intrinsic_dim: int = 480,
        seed: int = 42
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.r = r
        self.intrinsic_dim = intrinsic_dim
        
        # Generate fixed random indices for A and B matrices
        rng = np.random.RandomState(seed)
        index_A = rng.randint(0, intrinsic_dim, size=(in_dim, r))
        index_B = rng.randint(0, intrinsic_dim, size=(r, out_dim))
        
        # Register as buffers (not parameters, won't be updated by optimizer)
        self.register_buffer('index_A', torch.tensor(index_A, dtype=torch.long))
        self.register_buffer('index_B', torch.tensor(index_B, dtype=torch.long))
        
        # Normalization factors will be computed after all modules are created
        self.register_buffer('norm_factor_A', torch.ones(in_dim, r))
        self.register_buffer('norm_factor_B', torch.ones(r, out_dim))
        
        # Initialize theta_d from U(-0.02, 0.02) as per Uni-LoRA paper
        theta_d_init = np.random.uniform(-0.02, 0.02, size=intrinsic_dim)
        self.register_buffer('theta_d', torch.tensor(theta_d_init, dtype=torch.float32))
        
        # Scaling factor (similar to LoRA's alpha/r)
        self.scaling = 1.0
        
    def set_theta_d(self, theta_d: np.ndarray):
        """Set the low-dimensional parameter vector from numpy array."""
        theta_d_tensor = torch.tensor(theta_d, dtype=torch.float32, device=self.theta_d.device)
        self.theta_d.copy_(theta_d_tensor)
    
    def update_norm_factors(self, norm_factor_A: torch.Tensor, norm_factor_B: torch.Tensor):
        """Update normalization factors (computed globally based on index frequencies)."""
        self.norm_factor_A.copy_(norm_factor_A.to(self.norm_factor_A.device))
        self.norm_factor_B.copy_(norm_factor_B.to(self.norm_factor_B.device))
    
    def get_lora_A(self) -> torch.Tensor:
        """Construct LoRA A matrix through index lookup."""
        # A: [in_dim, r]
        A = self.theta_d[self.index_A] * self.norm_factor_A
        return A
    
    def get_lora_B(self) -> torch.Tensor:
        """Construct LoRA B matrix through index lookup."""
        # B: [r, out_dim]
        B = self.theta_d[self.index_B] * self.norm_factor_B
        return B
    
    def forward(self, x: torch.Tensor, original_output: torch.Tensor) -> torch.Tensor:
        """
        Compute LoRA delta and add to original output.
        
        Args:
            x: Input tensor of shape [batch, seq_len, in_dim]
            original_output: Output from original linear layer [batch, seq_len, out_dim]
            
        Returns:
            Modified output with LoRA delta added
        """
        A = self.get_lora_A()  # [in_dim, r]
        B = self.get_lora_B()  # [r, out_dim]
        
        # Efficient computation: (x @ A) @ B instead of x @ (B @ A)
        # x: [batch, seq_len, in_dim]
        # x @ A: [batch, seq_len, r]
        # (x @ A) @ B: [batch, seq_len, out_dim]
        lora_output = (x @ A) @ B * self.scaling
        
        return original_output + lora_output


def compute_norm_factors_for_module(
    lora_module: UniLoRAModule,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute normalization factors for a single Uni-LoRA module.
    
    The norm factor for each entry is 1/sqrt(n_k) where n_k is the
    frequency of index k across both index_A and index_B.
    
    Args:
        lora_module: A UniLoRAModule instance
        
    Returns:
        norm_factor_A: [in_dim, r]
        norm_factor_B: [r, out_dim]
    """
    intrinsic_dim = lora_module.intrinsic_dim
    index_A = lora_module.index_A  # [in_dim, r]
    index_B = lora_module.index_B  # [r, out_dim]
    
    # Count frequency of each index
    counts = torch.zeros(intrinsic_dim, device=index_A.device)
    
    # Flatten and count
    for idx in index_A.flatten():
        counts[idx] += 1
    for idx in index_B.flatten():
        counts[idx] += 1
    
    # Avoid division by zero
    counts = torch.clamp(counts, min=1)
    
    # Compute norm factors
    norm_factor_A = 1.0 / torch.sqrt(counts[index_A])
    norm_factor_B = 1.0 / torch.sqrt(counts[index_B])
    
    return norm_factor_A, norm_factor_B


def compute_global_norm_factors(
    lora_modules: List[UniLoRAModule],
) -> None:
    """
    Compute normalization factors across all LoRA modules globally.
    
    This follows the original Uni-LoRA paper where frequency counting
    is done across all modules.
    
    Args:
        lora_modules: List of all UniLoRAModule instances
    """
    if len(lora_modules) == 0:
        return
        
    intrinsic_dim = lora_modules[0].intrinsic_dim
    device = lora_modules[0].index_A.device
    
    # Count frequency of each index across all modules
    counts = torch.zeros(intrinsic_dim, device=device)
    
    for module in lora_modules:
        for idx in module.index_A.flatten():
            counts[idx] += 1
        for idx in module.index_B.flatten():
            counts[idx] += 1
    
    # Avoid division by zero
    counts = torch.clamp(counts, min=1)
    
    # Update norm factors for each module
    for module in lora_modules:
        norm_factor_A = 1.0 / torch.sqrt(counts[module.index_A])
        norm_factor_B = 1.0 / torch.sqrt(counts[module.index_B])
        module.update_norm_factors(norm_factor_A, norm_factor_B)


class UniLoRAConfig:
    """Configuration for Uni-LoRA."""
    
    def __init__(
        self,
        r: int = 4,
        intrinsic_dim: int = 480,
        target_modules: List[str] = None,
        scaling: float = 1.0,
        base_seed: int = 42,
    ):
        """
        Args:
            r: LoRA rank
            intrinsic_dim: Dimension of the low-dimensional vector theta_d
            target_modules: List of module names to apply LoRA (e.g., ['query', 'value'])
            scaling: Scaling factor for LoRA output
            base_seed: Base seed for index generation (each module gets a different seed)
        """
        self.r = r
        self.intrinsic_dim = intrinsic_dim
        self.target_modules = target_modules or ['query', 'value']
        self.scaling = scaling
        self.base_seed = base_seed
