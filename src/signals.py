"""Surprise and latent-geometry signal computations for Phase 1 & Phase 2."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def compute_s_1step(
    z_t: torch.Tensor, z_hat_1step: torch.Tensor
) -> torch.Tensor:
    """Euclidean 1-step prediction error ||z_t - z_hat_{t|t-1}||_2."""
    return torch.linalg.vector_norm(
        z_t.float() - z_hat_1step.float(), ord=2, dim=-1
    )


def compute_s_plan_raw(
    z_t: torch.Tensor, z_hat_plan: torch.Tensor
) -> torch.Tensor:
    """Euclidean error against cached plan rollout ||z_t - z_hat_plan_t||_2."""
    return torch.linalg.vector_norm(
        z_t.float() - z_hat_plan.float(), ord=2, dim=-1
    )


def compute_s_cos(z_t: torch.Tensor, z_hat: torch.Tensor) -> torch.Tensor:
    """Cosine surprise 1 - cos(z_t, z_hat)."""
    return 1.0 - F.cosine_similarity(z_t.float(), z_hat.float(), dim=-1)


def compute_sigreg_shell_drift(z_t: torch.Tensor) -> torch.Tensor:
    """SIGReg isotropic Gaussian shell drift r_t = | ||z_t||_2 - sqrt(d) |."""
    d = z_t.shape[-1]
    z_norm = torch.linalg.vector_norm(z_t.float(), ord=2, dim=-1)
    return torch.abs(z_norm - math.sqrt(float(d)))


def compute_elite_std(elite_tensor: torch.Tensor) -> torch.Tensor:
    """Mean action standard deviation across CEM elites.

    Args:
        elite_tensor: Either CEMSolver's elite std tensor of shape
            ``(B, horizon, action_dim)`` or raw elite action samples of
            shape ``(B, K, horizon, action_dim)``.

    Returns:
        Per-env scalar mean elite std of shape ``(B,)``.
    """
    t = elite_tensor.float()
    if t.ndim == 4:
        t = t.std(dim=1)
    elif t.ndim != 3:
        raise ValueError(
            f'Expected 3D std or 4D elite samples tensor, got shape {tuple(t.shape)}'
        )
    return t.mean(dim=(-2, -1))


def compute_z_to_goal_dist(
    z_t: torch.Tensor, z_goal: torch.Tensor
) -> torch.Tensor:
    """Euclidean latent distance to goal embedding ||z_t - z_goal||_2."""
    return torch.linalg.vector_norm(z_t.float() - z_goal.float(), ord=2, dim=-1)


def compute_z_step_delta(
    z_t: torch.Tensor, z_prev: torch.Tensor
) -> torch.Tensor:
    """Step-to-step latent change ||z_t - z_{t-1}||_2."""
    return torch.linalg.vector_norm(z_t.float() - z_prev.float(), ord=2, dim=-1)


def compute_action_norm(action: torch.Tensor) -> torch.Tensor:
    """Euclidean norm of executed action vector ||a_t||_2."""
    return torch.linalg.vector_norm(action.float(), ord=2, dim=-1)


def compute_delta_goal_cost(
    goal_cost: float, prev_goal_cost: float
) -> float:
    """Change in CEM goal cost between consecutive replans."""
    if math.isnan(prev_goal_cost) or math.isnan(goal_cost):
        return float('nan')
    return float(goal_cost - prev_goal_cost)
