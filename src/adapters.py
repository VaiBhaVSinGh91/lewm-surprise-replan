"""World-model adapter abstractions and LeWM implementation."""

from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


_DTYPE_ALIASES: dict[str, torch.dtype] = {
    'float16': torch.float16,
    'fp16': torch.float16,
    'float32': torch.float32,
    'fp32': torch.float32,
    'bfloat16': torch.bfloat16,
    'bf16': torch.bfloat16,
}


def resolve_dtype(dtype: torch.dtype | str) -> torch.dtype:
    """Convert a string or torch.dtype into a canonical torch.dtype."""
    if isinstance(dtype, torch.dtype):
        return dtype
    key = str(dtype).lower()
    if key not in _DTYPE_ALIASES:
        raise ValueError(
            f'Unsupported dtype {dtype!r}; choose from {sorted(_DTYPE_ALIASES)}'
        )
    return _DTYPE_ALIASES[key]


class WorldModelAdapter(ABC):
    """Abstract interface wrapping a latent world model for planning and signals."""

    embed_dim: int
    history_size: int
    action_block: int

    @abstractmethod
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode pixel observations ``(B, T, C, H, W)`` or ``(B, C, H, W)``."""

    @abstractmethod
    def predict_one_step(
        self, z_history: torch.Tensor, action_history: torch.Tensor
    ) -> torch.Tensor:
        """Predict next latent embedding given context latents and action blocks."""

    @abstractmethod
    def latent_distance(
        self, z_a: torch.Tensor, z_b: torch.Tensor
    ) -> torch.Tensor:
        """Compute L2 distance between two latent tensors along the last axis."""

    @abstractmethod
    def cosine_distance(
        self, z_a: torch.Tensor, z_b: torch.Tensor
    ) -> torch.Tensor:
        """Compute cosine distance ``1 - cos(z_a, z_b)`` along the last axis."""

    @abstractmethod
    def plan_cem(
        self,
        info_dict: dict[str, Any],
        solver: Any,
        init_action: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run CEM planning and return solver outputs plus rollout predictions."""

    def predict_remaining_cost(
        self,
        z_hist: torch.Tensor,
        a_hist: torch.Tensor,
        remaining_actions: torch.Tensor,
        z_goal: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Roll forward ``remaining_actions`` from ``z_hist[:, -1]`` and return terminal goal MSE."""
        raise NotImplementedError(
            f'{type(self).__name__} does not implement predict_remaining_cost'
        )


class LeWMAdapter(WorldModelAdapter):
    """Adapter for ``stable_worldmodel.wm.lewm.LeWM`` (and compatible JEPA models)."""

    def __init__(
        self,
        model: nn.Module,
        history_size: int | None = None,
        action_block: int = 5,
        dtype: torch.dtype | str = torch.float16,
        device: str | torch.device = 'cuda',
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested for LeWMAdapter but unavailable.')
        self.dtype = resolve_dtype(dtype)
        self.model = model.to(self.device)
        self._ensure_eval()
        self.model.requires_grad_(False)

        self.history_size = (
            history_size
            if history_size is not None
            else int(getattr(getattr(model, 'predictor', None), 'num_frames', 3))
        )
        self.action_block = int(action_block)
        self.embed_dim = int(
            getattr(
                getattr(model, 'action_encoder', None),
                'emb_dim',
                getattr(getattr(model, 'predictor', None), 'input_dim', 192),
            )
        )

    def _ensure_eval(self) -> None:
        """Keep BatchNorm1d projectors and dropout strictly in eval mode."""
        if self.model.training:
            self.model.eval()
        for mod in self.model.modules():
            if isinstance(mod, nn.BatchNorm1d) and mod.training:
                mod.eval()

    def _autocast_ctx(self):
        if self.device.type == 'cuda' and self.dtype != torch.float32:
            return torch.amp.autocast('cuda', dtype=self.dtype)
        return contextlib.nullcontext()

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, T, C, H, W)`` or ``(B, C, H, W)`` pixels into float32 latents."""
        self._ensure_eval()
        squeeze_t = pixels.ndim == 4
        if squeeze_t:
            pixels = pixels.unsqueeze(1)
        elif pixels.ndim != 5:
            raise ValueError(
                f'Expected 4D or 5D pixels tensor, got shape {tuple(pixels.shape)}'
            )

        pixels = pixels.to(self.device, non_blocking=True)
        with self._autocast_ctx():
            out = self.model.encode({'pixels': pixels})
        emb = out['emb'].float()
        return emb.squeeze(1) if squeeze_t else emb

    @torch.no_grad()
    def predict_one_step(
        self, z_history: torch.Tensor, action_history: torch.Tensor
    ) -> torch.Tensor:
        """Predict next latent embedding without zero-padding when ``t < L``.

        Matches ``LeWM.rollout`` by passing the available variable-length
        history window ``1..history_size`` into ``ARPredictor`` / ``Predictor``.
        """
        self._ensure_eval()
        if z_history.ndim == 2:
            z_history = z_history.unsqueeze(1)
        if action_history.ndim == 2:
            action_history = action_history.unsqueeze(1)
        if z_history.shape[:2] != action_history.shape[:2]:
            raise ValueError(
                f'History length mismatch: z={tuple(z_history.shape)}, '
                f'action={tuple(action_history.shape)}'
            )

        z_ctx = z_history[:, -self.history_size :].to(self.device).float()
        act_ctx = action_history[:, -self.history_size :].to(self.device).float()

        with self._autocast_ctx():
            act_emb = self.model.action_encoder(act_ctx)
            preds = self.model.predict(z_ctx, act_emb)
        return preds[:, -1, :].float()

    def latent_distance(
        self, z_a: torch.Tensor, z_b: torch.Tensor
    ) -> torch.Tensor:
        """Compute L2 distance ``||z_a - z_b||_2``."""
        return torch.linalg.vector_norm(z_a.float() - z_b.float(), ord=2, dim=-1)

    def cosine_distance(
        self, z_a: torch.Tensor, z_b: torch.Tensor
    ) -> torch.Tensor:
        """Compute cosine distance ``1 - cos(z_a, z_b)``."""
        return 1.0 - F.cosine_similarity(z_a.float(), z_b.float(), dim=-1)

    @torch.no_grad()
    def plan_cem(
        self,
        info_dict: dict[str, Any],
        solver: Any,
        init_action: torch.Tensor | None = None,
        compute_z_hat: bool = True,
    ) -> dict[str, Any]:
        """Run CEMSolver under eval + optional fp16 autocast and roll out mean plan."""
        self._ensure_eval()
        with self._autocast_ctx():
            outputs = solver(info_dict, init_action=init_action)

        if compute_z_hat and 'actions' in outputs and 'pixels' in info_dict:
            actions = outputs['actions']  # (B, horizon, action_block_dim)
            h_init = info_dict['pixels'].shape[1]
            rollout_info = {}
            for k, v in info_dict.items():
                if torch.is_tensor(v):
                    rollout_info[k] = v.to(self.device).unsqueeze(1)
            action_seq = actions.unsqueeze(1).to(self.device)
            with self._autocast_ctx():
                rollout_out = self.model.rollout(
                    rollout_info, action_seq, history_size=self.history_size
                )
            pred_emb = rollout_out['predicted_emb'][:, 0].detach().float().cpu()
            outputs['z_init'] = pred_emb[:, :h_init, :]
            outputs['z_hat_plan'] = pred_emb[:, h_init:, :]

        return outputs

    @torch.no_grad()
    def predict_remaining_cost(
        self,
        z_hist: torch.Tensor,
        a_hist: torch.Tensor,
        remaining_actions: torch.Tensor,
        z_goal: torch.Tensor,
    ) -> tuple[torch.Tensor, int]:
        """Single batched predictor rollout from ``z_t`` over ``remaining_actions``.

        Args:
            z_hist: Context latent sequence ``(B, T_z, D)`` ending at current ``z_t``.
            a_hist: Past macro-action blocks ``(B, T_a, A_blk)`` executed prior to ``z_t``.
            remaining_actions: Remaining planned macro-action blocks ``(B, M, A_blk)``.
            z_goal: Goal latent embedding ``(B, D)`` (or ``(D,)``).

        Returns:
            Tuple ``(j_reeval, pred_passes)`` where ``j_reeval`` has shape ``(B,)``
            giving ``latent_distance(z_terminal, z_goal) ** 2`` (matching
            ``LeWM.criterion``) and ``pred_passes == B * M``.
        """
        self._ensure_eval()
        if z_hist.ndim == 2:
            z_hist = z_hist.unsqueeze(1)
        if remaining_actions.ndim == 2:
            remaining_actions = remaining_actions.unsqueeze(1)
        if z_goal.ndim == 1:
            z_goal = z_goal.unsqueeze(0).expand(z_hist.shape[0], -1)

        bsz = z_hist.shape[0]
        n_rem = remaining_actions.shape[1]
        if n_rem == 0:
            z_last = z_hist[:, -1, :].float().cpu()
            j_reeval = self.latent_distance(z_last, z_goal.float().cpu()).pow(2)
            return j_reeval, 0

        # Align the last n_past context frames before z_t with their executed actions.
        max_past = max(0, min(self.history_size - 1, z_hist.shape[1] - 1, a_hist.shape[1]))
        z_ctx = z_hist[:, -(max_past + 1) :].to(self.device).float()
        if max_past > 0:
            a_past = a_hist[:, -max_past:].to(self.device).float()
            act_seq = torch.cat(
                [a_past, remaining_actions.to(self.device).float()], dim=1
            )
        else:
            act_seq = remaining_actions.to(self.device).float()

        with self._autocast_ctx():
            act_emb = self.model.action_encoder(act_seq)
            z_list = list(z_ctx.unbind(dim=1))
            n_ctx = len(z_list)
            for m in range(n_rem):
                end = n_ctx + m
                lo = max(0, end - self.history_size)
                z_win = torch.stack(z_list[lo:end], dim=1)
                a_win = act_emb[:, lo:end]
                z_next = self.model.predict(z_win, a_win)[:, -1].float()
                z_list.append(z_next)

        z_terminal = z_list[-1].detach().float().cpu()
        j_reeval = self.latent_distance(z_terminal, z_goal.float().cpu()).pow(2)
        return j_reeval, int(bsz * n_rem)
