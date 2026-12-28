#!/usr/bin/env python
# coding=utf-8
"""
Uni-LoRA BBT: Black-Box Tuning with Uni-LoRA

This script combines:
1. Uni-LoRA's index-based lookup mechanism for constructing LoRA matrices
2. DeepBBT's divide-and-conquer black-box optimization
3. Manifold optimization support (Euclidean, DirectionMagnitude)

Each LoRA module has its own low-dimensional theta_d vector, optimized
using the truncated Riemannian (1+1)-ES (GeoES) in an alternating fashion.
"""

import argparse
import random
import time
import numpy as np
import torch


# ==================== Manifold Classes ====================


def compute_init_log_magnitude(intrinsic_dim: int, a: float = 0.02) -> float:
    """Compute initial log magnitude based on Uni-LoRA's U(-a, a) initialization.
    
    For a d-dimensional vector from U(-a, a), the expected norm is:
    E[||theta_d||] ≈ a * sqrt(d/3)
    
    So init_log_r = ln(a * sqrt(d/3))
    
    Args:
        intrinsic_dim: Dimension of theta_d
        a: Half-range of uniform distribution (default 0.02 for Uni-LoRA)
        
    Returns:
        Initial log magnitude (log_r)
    """
    expected_norm = a * np.sqrt(intrinsic_dim / 3)
    return np.log(expected_norm)


def get_manifold(manifold_type, dim, init_log_r=None):
    """Factory function to create manifold objects.
    
    Args:
        manifold_type: 'euclidean' or 'direction_magnitude'
        dim: Dimension of the Euclidean output (theta_d dimension)
        init_log_r: Initial log magnitude for DirectionMagnitudeManifold.
                    If None, auto-computed using: log_r = ln(0.02 * sqrt(d/3))
                    e.g., d=480 -> log_r ≈ -1.4 (r ≈ 0.25)
    """
    if manifold_type == 'euclidean':
        return EuclideanManifold(dim)
    elif manifold_type == 'direction_magnitude':
        # Auto-compute init_log_r if not specified
        if init_log_r is None:
            init_log_r = compute_init_log_magnitude(dim)
        return DirectionMagnitudeManifold(dim, init_log_r=init_log_r)
    else:
        raise ValueError(f'Unknown manifold: {manifold_type}. Choose from [euclidean, direction_magnitude]')


class Manifold:
    """Base class for manifolds."""
    def __init__(self, dim):
        self.dim = dim
    
    def random_point(self):
        """Generate a random point on the manifold."""
        raise NotImplementedError
    
    def project_to_tangent(self, x, v):
        """Project vector v to tangent space at x."""
        raise NotImplementedError
    
    def retract(self, x, v):
        """Retract from tangent space back to manifold."""
        raise NotImplementedError
    
    def to_euclidean(self, x):
        """Convert manifold point to Euclidean vector."""
        raise NotImplementedError


class EuclideanManifold(Manifold):
    """Standard Euclidean space (no constraint)."""
    def __init__(self, dim):
        super().__init__(dim)
        self.output_dim = dim
    
    def random_point(self):
        return np.zeros(self.dim)
    
    def project_to_tangent(self, x, v):
        return v  # No projection needed
    
    def retract(self, x, v):
        return x + v  # Simple addition
    
    def to_euclidean(self, x):
        """Convert manifold point to Euclidean vector for theta_d."""
        return x  # Already Euclidean


class DirectionMagnitudeManifold(Manifold):
    """Manifold where z = r * u, with u on S^{dim-1} and r > 0.
    
    Parameterization: We store (log_r, u) where:
    - log_r ∈ R (1 dimension) 
    - u ∈ R^dim is a unit vector on S^{dim-1} (dim dimensions, but 1 DoF constrained)
    
    Internal representation: dim+1 dimensional vector [log_r, u_1, u_2, ..., u_dim]
    Output (to_euclidean): dim dimensional vector r * u
    
    This separates the "direction" (on sphere) from "magnitude" (positive real).
    For BBT: This allows the optimizer to separately explore:
    - Which direction in the intrinsic space to move (u on unit sphere)
    - How far to go in that direction (r = exp(log_r) > 0)
    
    For Uni-LoRA with theta_d ~ U(-0.02, 0.02):
    - Expected norm: E[||theta_d||] ≈ 0.02 * sqrt(d/3)
    - Use compute_init_log_magnitude(d) to get appropriate init_log_r
    """
    def __init__(self, dim, init_log_r=None):
        # Note: internal dimension is dim+1 (log_r + u), but output is dim
        super().__init__(dim + 1)  # Internal dimension for optimizer
        self.output_dim = dim  # Actual output dimension for theta_d
        # Auto-compute init_log_r if not specified
        if init_log_r is None:
            init_log_r = compute_init_log_magnitude(dim)
        self.init_log_r = init_log_r  # Initial log magnitude
        
    def _to_direction_magnitude(self, z):
        """Convert z to (log_r, u) representation.
        z = [log_r, u_1, u_2, ..., u_dim] where u is on S^{dim-1}."""
        log_r = z[0]
        u = z[1:]  # dim-dimensional unit vector
        return log_r, u
    
    def _to_z(self, log_r, u):
        """Convert (log_r, u) back to internal z vector."""
        return np.concatenate([[log_r], u])
    
    def to_euclidean(self, z):
        """Convert manifold point to Euclidean vector for theta_d.
        
        Returns: r * u as a dim-dimensional vector (output_dim = dim).
        """
        log_r, u = self._to_direction_magnitude(z)
        r = np.exp(np.clip(log_r, -10, 10))  # Clip to prevent overflow
        # Normalize u to unit vector (should already be, but ensure numerical stability)
        norm_u = np.linalg.norm(u)
        if norm_u > 1e-10:
            u_normalized = u / norm_u
        else:
            u_normalized = np.zeros(self.output_dim)
            u_normalized[0] = 1.0
        return r * u_normalized
    
    def random_point(self):
        """Generate a random point on the manifold."""
        log_r = self.init_log_r
        u = np.random.randn(self.output_dim)
        u = u / np.linalg.norm(u)  # Normalize to unit sphere
        return self._to_z(log_r, u)
    
    def project_to_tangent(self, z, v):
        """Project v to tangent space at z."""
        log_r, u = self._to_direction_magnitude(z)
        v_log_r = v[0]  # No projection needed for log_r (it's in R)
        v_u = v[1:]
        # Project v_u to tangent space of sphere: v - <v,u>u
        v_u_proj = v_u - np.dot(u, v_u) * u
        return self._to_z(v_log_r, v_u_proj)
    
    def retract(self, z, v):
        """Retraction: add for log_r, normalize for u."""
        log_r, u = self._to_direction_magnitude(z)
        v_log_r = v[0]
        v_u = v[1:]
        
        new_log_r = log_r + v_log_r
        new_u = u + v_u
        norm_new_u = np.linalg.norm(new_u)
        if norm_new_u < 1e-10:
            new_u = u  # Keep old direction if perturbation is too small
        else:
            new_u = new_u / norm_new_u
        
        return self._to_z(new_log_r, new_u)
    
# ==================== Evolution Strategy Classes ====================


class TruncatedRiemannianOnePlusOneES:
    """Truncated Riemannian (1+1)-ES with trust region.
    
    Supports decay schedules:
    - InverseSqrt: warmup + inverse-sqrt decay (Transformers-style)
      Let f(k) be:
        - warmup: f(k)=k/warmup_steps
        - decay:   f(k)=1/sqrt((k + (timescale-warmup_steps))/timescale)
      Then σ_k = σ_min + (σ_0 - σ_min) * f(k)
    - Linear: σ_k = σ_min + (σ_0 - σ_min) * (1 - k/budget)
    - Cosine: σ_k = σ_min + (σ_0 - σ_min) * (1 + cos(π * k/budget)) / 2
    """
    def __init__(
        self,
        manifold,
        sigma=1.0,
        truncation_radius=1.0,
        seed=None,
        budget=8000,
        sigma_min=0.0,
        decay_type='inverse_sqrt',
        warmup_steps=0,
        timescale=None,
    ):
        self.manifold = manifold
        self.dim = manifold.dim
        self.sigma0 = sigma  # Initial step size
        self.sigma = sigma
        self.sigma_min = sigma_min  # Minimum step size to prevent too small steps
        if decay_type is None:
            decay_type = 'inverse_sqrt'
        self.decay_type = decay_type  # 'inverse_sqrt', 'linear', or 'cosine'
        self.truncation_radius = truncation_radius
        self.budget = budget
        self.warmup_steps = int(warmup_steps) if warmup_steps is not None else 0
        # Good default for ES: timescale ~= budget (so decay is meaningful within the run)
        if timescale is None:
            timescale = self.budget if self.budget and self.budget > 0 else (self.warmup_steps or 10_000)
        self.timescale = int(timescale)
        self.num_evals = 0
        self.iteration = 0
        
        if seed is not None:
            np.random.seed(seed)
        
        # Initialize parent on the manifold
        self.parent = manifold.random_point()
        self.parent_fitness = None
        
        # For tracking truncation
        self.num_truncated = 0
        self.offspring = None
        
    def ask(self):
        """Generate one offspring with truncation mechanism."""
        # Update step size using decay schedule
        if self.decay_type == 'inverse_sqrt':
            # Transformers-style inverse-sqrt with warmup:
            k = int(self.iteration)
            warmup = max(0, int(self.warmup_steps))
            timescale = max(1, int(self.timescale))

            if k < warmup:
                factor = float(k) / float(max(1, warmup))
            else:
                shift = timescale - warmup
                factor = 1.0 / np.sqrt((k + shift) / timescale)

            self.sigma = self.sigma_min + (self.sigma0 - self.sigma_min) * factor
        elif self.decay_type in ['linear', 'cosine']:
            if self.budget and self.budget > 0:
                progress = min(self.iteration / self.budget, 1.0)  # Normalized progress [0, 1]
            else:
                # If budget is missing, fall back to inverse_sqrt without warmup
                progress = None

            if progress is None:
                self.sigma = max(self.sigma0 / np.sqrt(self.iteration + 1), self.sigma_min)
            elif self.decay_type == 'linear':
                decay_factor = 1.0 - progress
                self.sigma = self.sigma_min + (self.sigma0 - self.sigma_min) * decay_factor
            else:  # cosine
                decay_factor = (1.0 + np.cos(np.pi * progress)) / 2.0
                self.sigma = self.sigma_min + (self.sigma0 - self.sigma_min) * decay_factor
        else:
            raise ValueError(f"Unknown decay_type: {self.decay_type}. Choose from ['inverse_sqrt', 'linear', 'cosine']")
        
        # Sample tangent vector
        v_k = np.random.randn(self.dim)
        u_k = self.manifold.project_to_tangent(self.parent, v_k)
        
        # Normalize to get direction
        norm_u = np.linalg.norm(u_k)
        if norm_u > 1e-10:
            u_k = u_k / norm_u
        
        # Scale by step size
        tangent_step = self.sigma * u_k
        
        # Truncation: check if ||σ_k * u_k|| <= R
        step_norm = np.linalg.norm(tangent_step)
        if step_norm <= self.truncation_radius:
            # Accept the step
            self.offspring = self.manifold.retract(self.parent, tangent_step)
            self.truncated = False
        else:
            # Truncate: no trial move
            self.offspring = self.parent.copy()
            self.truncated = True
            self.num_truncated += 1
        
        return [self.offspring]
    
    def tell(self, solutions, fitnesses):
        """Update based on fitness."""
        self.iteration += 1
        
        # Only evaluate and update if not truncated
        if not self.truncated:
            self.num_evals += 1
            offspring_fitness = fitnesses[0]
            
            # Handle NaN fitness (use parent fitness or inf as fallback)
            if not np.isfinite(offspring_fitness):
                if self.parent_fitness is not None and np.isfinite(self.parent_fitness):
                    offspring_fitness = self.parent_fitness
                else:
                    offspring_fitness = float('inf')
            
            # Selection: keep better solution
            if self.parent_fitness is None or offspring_fitness <= self.parent_fitness:
                self.parent = self.offspring.copy()
                self.parent_fitness = offspring_fitness
        # If truncated, parent stays the same (no function evaluation needed)
    
    def stop(self):
        """Stop when budget of evaluations is reached."""
        return self.num_evals >= self.budget
    
    @property
    def result(self):
        return type('Result', (), {'xbest': self.parent, 'fbest': self.parent_fitness})()
    
    def get_stats(self):
        """Return statistics about truncation."""
        return {
            'num_evals': self.num_evals,
            'num_iterations': self.iteration,
            'num_truncated': self.num_truncated,
            'truncation_rate': self.num_truncated / max(self.iteration, 1),
        }


from fastNLP import cache_results, Tester, DataSet
from transformers import RobertaConfig, RobertaTokenizer, RobertaForMaskedLM
from sklearn.metrics import f1_score

# Import custom modules
from models.unilora_module import UniLoRAConfig, compute_global_norm_factors
from models.unilora_modeling_roberta import UniLoRARobertaForMaskedLM
from utils import hinge_loss

# Import dataloaders and metrics
from dataloaders.dataloader import (
    SST2Loader, AGNewsLoader, YelpPLoader, DBPediaLoader, 
    RTELoader, MRPCLoader, SNLILoader
)
from metrics.metrics import (
    SST2Metric, AGNewsMetric, YelpPMetric, DBPediaMetric,
    RTEMetric, MRPCMetric, SNLIMetric
)


def parse_args():
    parser = argparse.ArgumentParser(description='Uni-LoRA BBT: Black-Box Tuning with Uni-LoRA')
    
    # Model arguments
    parser.add_argument("--model_name", default='roberta-large',
                        choices=['roberta-base', 'roberta-large'], type=str,
                        help='Pretrained model name')
    parser.add_argument("--task_name", default='sst2', type=str,
                        choices=['sst2', 'agnews', 'yelpp', 'dbpedia', 'rte', 'mrpc', 'snli'],
                        help='Task name')
    
    # LoRA arguments
    parser.add_argument("--lora_r", default=4, type=int,
                        help='LoRA rank')
    parser.add_argument("--intrinsic_dim", default=480, type=int,
                        help='Dimension of theta_d for each LoRA module')
    parser.add_argument("--target_modules", default='query,value', type=str,
                        help='Comma-separated list of target modules (query, key, value)')
    parser.add_argument("--lora_scaling", default=1.0, type=float,
                        help='Scaling factor for LoRA output')
    
    # Training arguments
    parser.add_argument("--k_shot", default=16, type=int,
                        help='Number of examples per class for few-shot learning')
    parser.add_argument("--batch_size", default=32, type=int,
                        help='Batch size for evaluation')
    parser.add_argument("--budget", default=8000, type=int,
                        help='Total API budget (number of forward passes)')
    parser.add_argument("--sigma", default=1.0, type=float,
                        help='Initial step size for ES')
    
    # Optimization algorithm
    parser.add_argument("--alg", default='TruncatedOnePlusOne', type=str, choices=['TruncatedOnePlusOne'],
                        help='Optimization algorithm: truncated Riemannian (1+1)-ES (GeoES)')
    
    # Manifold arguments
    parser.add_argument("--manifold", default='direction_magnitude', type=str,
                        choices=['euclidean', 'direction_magnitude'],
                        help='Manifold constraint: euclidean (no constraint) or direction_magnitude (r*u with u on sphere)')
    parser.add_argument("--truncation_radius", default=1e8, type=float,
                        help='Truncation radius R for the truncated (1+1)-ES')
    parser.add_argument("--sigma_min", default=0.0, type=float,
                        help='Minimum step size (sigma) for Truncated (1+1)-ES to prevent too small steps')
    parser.add_argument("--sigma_decay_type", default='inverse_sqrt', type=str,
                        choices=['inverse_sqrt', 'linear', 'cosine'],
                        help='Decay schedule for sigma. Default: inverse_sqrt (Transformers-style warmup + inverse-sqrt). '
                             'Options: linear (σ_k = σ_min + (σ_0-σ_min)*(1-k/budget)) '
                             'or cosine (σ_k = σ_min + (σ_0-σ_min)*(1+cos(π*k/budget))/2)')
    parser.add_argument("--sigma_warmup_steps", default=0, type=int,
                        help='Warmup steps for inverse_sqrt schedule (linear ramp from 0 to 1). Default 0.')
    parser.add_argument("--sigma_timescale", default=1, type=int,
                        help='Timescale T for the inverse_sqrt schedule sigma_0 / sqrt(1 + k / T). T = 1 gives sigma_0 / sqrt(k + 1), as in the paper.')
    parser.add_argument("--init_log_magnitude", default=None, type=float,
                        help='Initial log magnitude (log_r) for DirectionMagnitudeManifold. '
                             'If not specified, auto-computed from intrinsic_dim using formula: '
                             'log_r = ln(0.02 * sqrt(d/3)). For d=480: log_r ≈ -1.4 (r ≈ 0.25)')
    
    # Other arguments
    parser.add_argument("--device", default='cuda:0', type=str,
                        help='Device to use')
    parser.add_argument("--seed", default=42, type=int,
                        help='Random seed')
    parser.add_argument("--loss_type", default='ce', type=str,
                        choices=['ce', 'hinge', 'perf'],
                        help='Loss type')
    parser.add_argument("--print_every", default=50, type=int,
                        help='Print frequency')
    parser.add_argument("--eval_every", default=100, type=int,
                        help='Evaluation frequency')


    return parser.parse_args()


class UniLoRAForwardAPI:
    """API for forward pass with Uni-LoRA model."""
    
    def __init__(
        self,
        model_name: str,
        task_name: str,
        lora_config: UniLoRAConfig,
        loss_type: str = 'ce',
        print_every: int = 50,
        eval_every: int = 100,
        device: str = 'cuda:0',
        tokenizer=None,
        manifold_type: str = 'euclidean',
        init_log_magnitude: float = None,
    ):
        self.model_name = model_name
        self.task_name = task_name
        self.loss_type = loss_type
        self.print_every = print_every
        self.eval_every = eval_every
        self.device = device
        self.lora_config = lora_config
        self.manifold_type = manifold_type
        self.init_log_magnitude = init_log_magnitude
        
        # Load config and model
        self.config = RobertaConfig.from_pretrained(model_name)
        
        # Create model with lora_config first, then load pretrained weights
        self.model = UniLoRARobertaForMaskedLM(self.config, lora_config=lora_config)
        
        # Load pretrained weights from RoBERTa
        pretrained_model = RobertaForMaskedLM.from_pretrained(model_name)
        
        # Copy weights from pretrained model to our model
        self._load_pretrained_weights(pretrained_model)
        del pretrained_model
        
        self.model.lm_head.bias = torch.nn.parameter.Parameter(
            torch.zeros(self.config.vocab_size)
        )
        self.model.to(device)
        self.model.eval()
        
        # Get LoRA modules info
        self.all_lora_modules = self.model.get_all_lora_modules()
        
        # Compute normalization factors for all LoRA modules
        lora_module_list = [module for _, _, module in self.all_lora_modules]
        compute_global_norm_factors(lora_module_list)
        
        # Create manifold for each module
        self.manifolds = {}
        for layer_idx, name, module in self.all_lora_modules:
            key = (layer_idx, name)
            self.manifolds[key] = get_manifold(manifold_type, lora_config.intrinsic_dim, init_log_r=init_log_magnitude)
        
        # Store best manifold point for each module (may be different dim than theta_d for non-Euclidean manifolds)
        self.best_manifold_point = {}
        for layer_idx, name, module in self.all_lora_modules:
            key = (layer_idx, name)
            manifold = self.manifolds[key]
            self.best_manifold_point[key] = manifold.random_point()
        
        # Setup metric
        self._setup_metric(task_name, tokenizer)
        
        # Tracking
        self.best_train_perf = 0.0
        self.best_dev_perf = 0.0
        self.num_call = 0
    
    def _load_pretrained_weights(self, pretrained_model):
        """Load weights from pretrained RoBERTa model."""
        # Get state dicts
        pretrained_state = pretrained_model.state_dict()
        model_state = self.model.state_dict()
        
        # Map pretrained weights to our model
        loaded_keys = []
        for key in pretrained_state:
            if key in model_state:
                if pretrained_state[key].shape == model_state[key].shape:
                    model_state[key] = pretrained_state[key]
                    loaded_keys.append(key)
        
        # Load the updated state dict
        self.model.load_state_dict(model_state, strict=False)
        
    def _setup_metric(self, task_name, tokenizer):
        """Setup metric based on task."""
        if task_name == 'sst2':
            self.metric = SST2Metric(target='labels', pred='logits', tokenizer=tokenizer)
            self.metric_key = 'acc'
            self.metric_name = 'SST2Metric'
        elif task_name == 'agnews':
            self.metric = AGNewsMetric(target='labels', pred='logits', tokenizer=tokenizer)
            self.metric_key = 'acc'
            self.metric_name = 'AGNewsMetric'
        elif task_name == 'yelpp':
            self.metric = YelpPMetric(target='labels', pred='logits', tokenizer=tokenizer)
            self.metric_key = 'acc'
            self.metric_name = 'YelpPMetric'
        elif task_name == 'dbpedia':
            self.metric = DBPediaMetric(target='labels', pred='logits', tokenizer=tokenizer)
            self.metric_key = 'acc'
            self.metric_name = 'DBPediaMetric'
        elif task_name == 'rte':
            self.metric = RTEMetric(target='labels', pred='logits', tokenizer=tokenizer)
            self.metric_key = 'acc'
            self.metric_name = 'RTEMetric'
        elif task_name == 'mrpc':
            self.metric = MRPCMetric(target='labels', pred='logits', tokenizer=tokenizer)
            self.metric_key = 'f1'
            self.metric_name = 'MRPCMetric'
        elif task_name == 'snli':
            self.metric = SNLIMetric(target='labels', pred='logits', tokenizer=tokenizer)
            self.metric_key = 'acc'
            self.metric_name = 'SNLIMetric'
        else:
            raise NotImplementedError(f"Task {task_name} not supported")
        
        self.margin = self.metric.margin
        self.ce_loss = torch.nn.CrossEntropyLoss(reduction='mean')
        
    def set_theta_d(self, layer_idx: int, module_name: str, manifold_point: np.ndarray):
        """Set theta_d for a specific module from manifold point."""
        key = (layer_idx, module_name)
        manifold = self.manifolds[key]
        # Convert manifold point to Euclidean theta_d
        theta_d = manifold.to_euclidean(manifold_point)
        self.model.set_theta_d_for_module(layer_idx, module_name, theta_d)
        
    def set_all_theta_d_from_best(self):
        """Set all theta_d from stored best manifold points."""
        # Convert all manifold points to Euclidean theta_d
        theta_d_dict = {}
        for key, manifold_point in self.best_manifold_point.items():
            manifold = self.manifolds[key]
            theta_d_dict[key] = manifold.to_euclidean(manifold_point)
        self.model.set_all_theta_d(theta_d_dict)
    
        
    def calc_metric(self, logits, target):
        """Calculate loss and performance metric."""
        label_map = self.metric.label_map
        
        converted_target = target.clone()
        for key, val in label_map.items():
            converted_target[target == key] = val
        interest_index = list(label_map.keys())
        logits = logits[:, interest_index]
        pred = logits.argmax(dim=-1)
        
        if self.metric_key == 'acc':
            perf = (pred == converted_target).sum() / len(target)
        elif self.metric_key == 'f1':
            perf = f1_score(
                converted_target.detach().cpu().numpy().tolist(),
                pred.detach().cpu().numpy().tolist()
            )
        else:
            raise KeyError(f'Only support [acc, f1], got {self.metric_key}')
        
        if self.loss_type == 'hinge':
            loss = hinge_loss(logits, converted_target, margin=self.margin, reduction='sum').item() / len(target)
        elif self.loss_type == 'ce':
            loss = self.ce_loss(logits, converted_target).item()
        elif self.loss_type == 'perf':
            loss = -1 * perf
        else:
            raise KeyError(f'Only support [hinge, ce, perf], got {self.loss_type}')
        
        return loss, perf
    
    def eval(
        self,
        manifold_point: np.ndarray = None,
        layer_idx: int = None,
        module_name: str = None,
        train_data: dict = None,
        dev_data: dict = None,
        test_data=None,
    ):
        """
        Evaluate with given manifold point.
        
        If test_data is provided, evaluate on test set with best manifold points.
        Otherwise, evaluate on train/dev data for optimization.
        
        Args:
            manifold_point: Point on the manifold (will be converted to theta_d via to_euclidean)
        """
        self.num_call += 1
        
        # Set theta_d if provided
        if manifold_point is not None and layer_idx is not None and module_name is not None:
            # First, restore all best theta_d
            self.set_all_theta_d_from_best()
            # Then, set the current theta_d for optimization
            self.set_theta_d(layer_idx, module_name, manifold_point)
        
        # Test evaluation
        if test_data is not None:
            self.set_all_theta_d_from_best()
            test_tester = Tester(
                data=test_data, model=self.model, metrics=self.metric,
                batch_size=32, num_workers=1, device=self.device, use_tqdm=True
            )
            results = test_tester.test()
            test_acc = results[self.metric_name][self.metric_key]
            return test_acc
        
        # Training evaluation
        for k, v in train_data.items():
            train_data[k] = v.to(self.device)
            
        with torch.no_grad():
            outputs = self.model(
                input_ids=train_data['input_ids'],
                attention_mask=train_data['attention_mask'],
                mask_pos=train_data['mask_pos'],
            )
            logits = outputs['logits']
        
        loss, perf = self.calc_metric(logits, train_data['labels'])


        if perf > self.best_train_perf:
            self.best_train_perf = perf
        
        if self.num_call % self.print_every == 0:
            print(
                '[# API Calls {}] loss: {}. Current perf: {}. Best perf so far: {}'.format(
                    self.num_call,
                    round(float(loss), 4),
                    round(float(perf), 4),
                    round(float(self.best_train_perf), 4)))
        
        # Dev evaluation
        if self.num_call % self.eval_every == 0 and dev_data is not None:
            print('********* Evaluated on dev set *********')
            for k, v in dev_data.items():
                dev_data[k] = v.to(self.device)
            with torch.no_grad():
                logits = self.model(
                    input_ids=dev_data['input_ids'],
                    attention_mask=dev_data['attention_mask'],
                    mask_pos=dev_data['mask_pos'],
                )['logits']
            
            dev_loss, dev_perf = self.calc_metric(logits, dev_data['labels'])


            if dev_perf > self.best_dev_perf:
                self.best_dev_perf = dev_perf
                # Update best manifold point for current module
                if manifold_point is not None:
                    key = (layer_idx, module_name)
                    self.best_manifold_point[key] = manifold_point.copy()

            
            print('Dev loss: {}. Dev perf: {}. Best dev perf: {}'.format(
                round(float(dev_loss), 4),
                round(float(dev_perf), 4),
                round(float(self.best_dev_perf), 4)))
            print('********* Done *********')
        
        return loss


def construct_true_few_shot_data(train_data, k_shot, model_name):
    """Construct few-shot training and dev data."""
    train_label_count = {}
    dev_label_count = {}
    new_train_data = DataSet()
    new_dev_data = DataSet()
    all_indices = [_ for _ in range(len(train_data))]
    np.random.shuffle(all_indices)

    for index in all_indices:
        label = train_data[index]['labels']
        if label < 0:
            continue

        if label not in train_label_count:
            train_label_count[label] = 0
        if label not in dev_label_count:
            dev_label_count[label] = 0

        if train_label_count[label] < k_shot:
            new_train_data.append(train_data[index])
            train_label_count[label] += 1
        elif dev_label_count[label] < k_shot:
            new_dev_data.append(train_data[index])
            dev_label_count[label] += 1

    new_train_data.set_input("input_ids", "attention_mask", "mask_pos")
    new_dev_data.set_input("input_ids", "attention_mask", "mask_pos")
    new_train_data.set_target("labels")
    new_dev_data.set_target("labels")
    
    return new_train_data, new_dev_data


def main():
    args = parse_args()
    
    # Set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Parse target modules
    target_modules = args.target_modules.split(',')
    
    # Device
    device = args.device
    
    # Tokenizer
    tokenizer = RobertaTokenizer.from_pretrained(args.model_name)
    
    # Load data
    cache_fn = f"caches/data_{args.model_name.replace('/', '-')}_{args.task_name}_50_{args.seed}.pt"
    
    DataLoader = {
        'sst2': SST2Loader,
        'agnews': AGNewsLoader,
        'yelpp': YelpPLoader,
        'dbpedia': DBPediaLoader,
        'rte': RTELoader,
        'mrpc': MRPCLoader,
        'snli': SNLILoader,
    }
    
    @cache_results(cache_fn, _refresh=False)
    def get_data(task_name, tokenizer):
        if task_name in ['agnews', 'yelpp', 'dbpedia', 'snli']:
            splits = ['train', 'test']
        else:
            splits = ['train', 'validation']
        # n_prompt_tokens=50 for compatibility with existing cache
        data_bundle = DataLoader[task_name](tokenizer=tokenizer, n_prompt_tokens=50).my_load(splits)
        return data_bundle
    
    data_bundle = get_data(task_name=args.task_name, tokenizer=tokenizer)
    
    if args.task_name in ['agnews', 'yelpp', 'dbpedia', 'snli']:
        train_data, test_data = data_bundle.get_dataset('train'), data_bundle.get_dataset('test')
    else:
        train_data, test_data = data_bundle.get_dataset('train'), data_bundle.get_dataset('validation')
    
    train_data, dev_data = construct_true_few_shot_data(train_data, args.k_shot, args.model_name)
    
    for ds in [train_data, dev_data, test_data]:
        ds.set_pad_val('input_ids', tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        ds.set_pad_val('attention_mask', 0)
    
    print(f'# of train data: {len(train_data)}')
    print(f'# of dev data: {len(dev_data)}')
    print(f'# of test data: {len(test_data)}')
    
    # Convert to tensors
    train_data_dict = {
        'input_ids': torch.tensor(train_data['input_ids'].get(list(range(len(train_data))))),
        'attention_mask': torch.tensor(train_data['attention_mask'].get(list(range(len(train_data))))),
        'mask_pos': torch.tensor(train_data['mask_pos'].get(list(range(len(train_data))))),
        'labels': torch.tensor(train_data['labels'].get(list(range(len(train_data))))),
    }
    dev_data_dict = {
        'input_ids': torch.tensor(dev_data['input_ids'].get(list(range(len(dev_data))))),
        'attention_mask': torch.tensor(dev_data['attention_mask'].get(list(range(len(dev_data))))),
        'mask_pos': torch.tensor(dev_data['mask_pos'].get(list(range(len(dev_data))))),
        'labels': torch.tensor(dev_data['labels'].get(list(range(len(dev_data))))),
    }
    
    # Create LoRA config
    lora_config = UniLoRAConfig(
        r=args.lora_r,
        intrinsic_dim=args.intrinsic_dim,
        target_modules=target_modules,
        scaling=args.lora_scaling,
        base_seed=args.seed,
    )
    
    # Compute init_log_magnitude if not specified
    if args.init_log_magnitude is None:
        actual_init_log_magnitude = compute_init_log_magnitude(args.intrinsic_dim)
    else:
        actual_init_log_magnitude = args.init_log_magnitude
    
    # Create model forward API
    model_forward_api = UniLoRAForwardAPI(
        model_name=args.model_name,
        task_name=args.task_name,
        lora_config=lora_config,
        loss_type=args.loss_type,
        print_every=args.print_every,
        eval_every=args.eval_every,
        device=device,
        tokenizer=tokenizer,
        manifold_type=args.manifold,
        init_log_magnitude=actual_init_log_magnitude,
    )
    
    # Get all LoRA modules for optimization
    all_lora_modules = model_forward_api.all_lora_modules
    num_modules = len(all_lora_modules)
    
    print('=== Uni-LoRA BBT Configuration ===')
    print('Model: {}'.format(args.model_name))
    print('Task: {}'.format(args.task_name))
    print('LoRA Rank: {}'.format(args.lora_r))
    print('Intrinsic Dim (per module): {}'.format(args.intrinsic_dim))
    print('Target Modules: {}'.format(target_modules))
    print('Number of LoRA Modules: {}'.format(num_modules))
    print('Total Trainable Parameters: {}'.format(num_modules * args.intrinsic_dim))
    print('Algorithm: {}'.format(args.alg))
    print('Manifold: {}'.format(args.manifold))
    if args.manifold == 'direction_magnitude':
        init_magnitude = np.exp(actual_init_log_magnitude)
        print('Init Log Magnitude: {:.4f} (r = {:.4f}) {}'.format(
            actual_init_log_magnitude, 
            init_magnitude,
            '(auto-computed)' if args.init_log_magnitude is None else '(user-specified)'
        ))
    if args.alg == 'TruncatedOnePlusOne':
        print('Truncation Radius: {}'.format(args.truncation_radius))
        print('Sigma Min: {}'.format(args.sigma_min))
        print('Sigma Decay Type: {}'.format(args.sigma_decay_type))
        if args.sigma_decay_type == 'inverse_sqrt':
            print('Sigma Warmup Steps: {}'.format(args.sigma_warmup_steps))
            print('Sigma Timescale: {}'.format(args.sigma_timescale if args.sigma_timescale is not None else 'auto(per-module budget)'))
    print('Budget: {}'.format(args.budget))
    print('================================')
    
    # Create optimizers for each module (DeepBBT-style divide-and-conquer)
    es_list = []
    
    if args.alg == 'TruncatedOnePlusOne':
        # Truncated (1+1)-ES with Riemannian manifold optimization
        for i, (layer_idx, name, module) in enumerate(all_lora_modules):
            key = (layer_idx, name)
            manifold = model_forward_api.manifolds[key]
            per_module_budget = args.budget // num_modules
            per_module_timescale = args.sigma_timescale if args.sigma_timescale is not None else per_module_budget
            es = TruncatedRiemannianOnePlusOneES(
                manifold=manifold,
                sigma=args.sigma,
                truncation_radius=args.truncation_radius,
                seed=args.seed + i,  # Different seed for each module
                budget=per_module_budget,
                sigma_min=args.sigma_min,
                decay_type=args.sigma_decay_type,
                warmup_steps=args.sigma_warmup_steps,
                timescale=per_module_timescale,
            )
            es_list.append((layer_idx, name, es))
        
        popsize = 1  # (1+1)-ES evaluates one solution at a time
    else:
        raise ValueError(f'Unknown algorithm: {args.alg}. Choose from [TruncatedOnePlusOne]')
    
    # Optimization loop (DeepBBT-style alternating optimization)
    start_time = time.time()
    
    budget_per_round = popsize * num_modules
    num_rounds = args.budget // budget_per_round
    
    print('\n=== Starting Optimization ===')
    print(f'Budget per round: {budget_per_round}')
    print(f'Total rounds: {num_rounds}')
    print(f'Modules per round: {num_modules}')
    print('=' * 50)

    
    for round_idx in range(num_rounds):
        print(f'\n[Round {round_idx + 1}/{num_rounds}]')
        round_start = time.time()
        
        for module_idx, (layer_idx, name, es) in enumerate(es_list):
            # Get candidate solutions (manifold points)
            solutions = es.ask()
            
            # Evaluate each solution
            fitnesses = []
            for x in solutions:
                loss = model_forward_api.eval(
                    manifold_point=x,
                    layer_idx=layer_idx,
                    module_name=name,
                    train_data=train_data_dict,
                    dev_data=dev_data_dict,
                )
                fitnesses.append(loss)
            
            # Update ES
            es.tell(solutions, fitnesses)
            
            # Store best manifold point
            best_x = es.result.xbest
            key = (layer_idx, name)
            model_forward_api.best_manifold_point[key] = best_x.copy()
            
            # Print module progress
            if (module_idx + 1) % 10 == 0 or (module_idx + 1) == num_modules:
                best_loss = es.result.fbest if es.result.fbest is not None else float('inf')
                print(f'  Module {module_idx + 1}/{num_modules} (Layer {layer_idx}, {name}) - Best loss: {best_loss:.4f}')
        
        round_time = time.time() - round_start
        print(f'Round {round_idx + 1} completed in {round_time:.1f}s. Best train perf: {model_forward_api.best_train_perf:.4f}, Best dev perf: {model_forward_api.best_dev_perf:.4f}')
        
    
    end_time = time.time()
    print('Done. Elapsed time: {} (mins)'.format((end_time - start_time) / 60))
    
    # Print truncation statistics
    if args.alg == 'TruncatedOnePlusOne':
        print('\n=== Truncation Statistics ===')
        total_evals = 0
        total_iterations = 0
        total_truncated = 0
        for layer_idx, name, es in es_list:
            stats = es.get_stats()
            total_evals += stats['num_evals']
            total_iterations += stats['num_iterations']
            total_truncated += stats['num_truncated']
        print(f'  Total iterations: {total_iterations}')
        print(f'  Total function evaluations: {total_evals}')
        print(f'  Total truncated iterations: {total_truncated}')
        print(f'  Overall truncation rate: {total_truncated / max(total_iterations, 1):.2%}')
        print('=' * 50)
    
    # Print manifold statistics
    if args.manifold == 'direction_magnitude':
        print('\n=== Manifold Statistics ===')
        magnitudes = []
        for key, manifold_point in model_forward_api.best_manifold_point.items():
            log_r = manifold_point[0]
            r = np.exp(np.clip(log_r, -10, 10))
            magnitudes.append(r)
        print(f'  Average magnitude: {np.mean(magnitudes):.4f}')
        print(f'  Min magnitude: {np.min(magnitudes):.4f}')
        print(f'  Max magnitude: {np.max(magnitudes):.4f}')
        print('=' * 50)
    
    # Final evaluation on test set
    print('Evaluate on test data...')
    test_acc = model_forward_api.eval(test_data=test_data)
    print('Test {}: {}'.format(model_forward_api.metric_key, round(test_acc, 4)))


if __name__ == '__main__':
    main()
