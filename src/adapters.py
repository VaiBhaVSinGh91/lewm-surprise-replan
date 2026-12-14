"""World-model adapter abstractions and LeWM implementation."""

from __future__ import annotations

import contextlib
import importlib
import math
import tarfile
from abc import ABC, abstractmethod
from pathlib import Path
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
    has_sigreg: bool = True

    @property
    def latent_shape(self) -> tuple[int, ...]:
        """Per-step latent tensor shape returned by ``encode``."""
        return (int(self.embed_dim),)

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


def patch_prejepa_unpickle() -> None:
    """Bind ``stable_worldmodel.wm.prejepa.module`` classes onto ``prejepa`` for unpickling."""
    pkg = importlib.import_module('stable_worldmodel.wm.prejepa')
    mod = importlib.import_module('stable_worldmodel.wm.prejepa.module')
    for attr in dir(mod):
        if not attr.startswith('_') and not hasattr(pkg, attr):
            setattr(pkg, attr, getattr(mod, attr))


def ensure_dinowm_noprop_checkpoint(
    env_key: str = 'pusht', cache_dir: str | Path | None = None
) -> Path:
    """Ensure ``<env_key>/dinowm_noprop_object.ckpt`` exists under SWM checkpoints cache.

    Downloads only ``<env_key>/ckpt/dinowm_noprop.tar.zst`` from ``robominh/lewm``
    (Hugging Face dataset mirror of the LeWM baseline archive) without any HDF5 datasets.
    """
    import stable_worldmodel as swm

    if env_key != 'pusht':
        raise ValueError(
            f"dinowm_noprop checkpoint download is currently configured only for 'pusht', got {env_key!r}"
        )
    ckpt_root = swm.data.utils.get_cache_dir(
        str(cache_dir) if cache_dir is not None else None,
        sub_folder='checkpoints',
    )
    env_ckpt_dir = Path(ckpt_root) / env_key
    obj_path = env_ckpt_dir / 'dinowm_noprop_object.ckpt'
    if obj_path.exists():
        return obj_path

    import zstandard
    from huggingface_hub import hf_hub_download

    env_ckpt_dir.mkdir(parents=True, exist_ok=True)
    dl_dir = Path(ckpt_root).parent / 'downloads'
    dl_dir.mkdir(parents=True, exist_ok=True)
    zst_path = Path(
        hf_hub_download(
            repo_id='robominh/lewm',
            repo_type='dataset',
            filename=f'{env_key}/ckpt/dinowm_noprop.tar.zst',
            local_dir=str(dl_dir),
        )
    )
    dctx = zstandard.ZstdDecompressor()
    with open(zst_path, 'rb') as fh:
        with dctx.stream_reader(fh) as reader:
            with tarfile.open(fileobj=reader, mode='r|') as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    extracted = tar.extractfile(member)
                    if extracted is None:
                        continue
                    dest = env_ckpt_dir / Path(member.name).name
                    with open(dest, 'wb') as out_f:
                        out_f.write(extracted.read())
    if not obj_path.exists():
        raise FileNotFoundError(
            f'Expected extracted checkpoint at {obj_path} from {zst_path}'
        )
    return obj_path


class DINOWMAdapter(WorldModelAdapter):
    """Adapter for ``stable_worldmodel.wm.prejepa.PreJEPA`` (DINO-WM / dinowm_noprop)."""

    has_sigreg: bool = False

    def __init__(
        self,
        model: nn.Module,
        history_size: int | None = None,
        action_block: int = 5,
        dtype: torch.dtype | str = torch.float16,
        device: str | torch.device = 'cuda',
        img_size: int | None = None,
        cost_chunk_size: int | None = None,
    ) -> None:
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested for DINOWMAdapter but unavailable.')
        self.dtype = resolve_dtype(dtype)
        self.model = model.to(self.device)
        self._ensure_eval()
        self.model.requires_grad_(False)
        if cost_chunk_size is not None:
            self.cost_chunk_size: int | None = int(cost_chunk_size)
        elif self.device.type == 'cuda':
            total_gb = torch.cuda.get_device_properties(
                self.device
            ).total_memory / (1024**3)
            self.cost_chunk_size = 100 if total_gb < 6.0 else None
        else:
            self.cost_chunk_size = None

        self.history_size = (
            int(history_size)
            if history_size is not None
            else int(getattr(model, 'history_size', 3))
        )
        self.action_block = int(action_block)

        pred = getattr(model, 'predictor', None)
        self.num_patches = int(getattr(pred, 'num_patches', 196))
        backbone_cfg = getattr(getattr(model, 'backbone', None), 'config', None)
        self.pixel_dim = int(getattr(backbone_cfg, 'hidden_size', 384))
        self.embed_dim = self.pixel_dim
        patch_size = int(getattr(backbone_cfg, 'patch_size', 14))
        if img_size is not None:
            self.img_size = int(img_size)
        else:
            side_patches = int(round(math.sqrt(self.num_patches)))
            self.img_size = (
                side_patches * patch_size
                if side_patches * side_patches == self.num_patches
                else 196
            )

    @property
    def latent_shape(self) -> tuple[int, ...]:
        """Per-step patch latent shape ``(num_patches, pixel_dim)``."""
        return (self.num_patches, self.pixel_dim)

    def _ensure_eval(self) -> None:
        if self.model.training:
            self.model.eval()
        for mod in self.model.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)) and mod.training:
                mod.eval()

    def _autocast_ctx(self):
        if self.device.type == 'cuda' and self.dtype != torch.float32:
            return torch.amp.autocast('cuda', dtype=self.dtype)
        return contextlib.nullcontext()

    def clear_rollout_caches(self) -> None:
        """Clear PreJEPA ``_init_cached_info`` / ``_goal_cached_info`` across episodes & plans."""
        for attr in ('_init_cached_info', '_goal_cached_info'):
            if hasattr(self.model, attr):
                delattr(self.model, attr)

    def _flatten_patches(self, z: torch.Tensor) -> torch.Tensor:
        if (
            z.ndim >= 2
            and z.shape[-2] == self.num_patches
            and z.shape[-1] == self.pixel_dim
        ):
            return z.reshape(*z.shape[:-2], self.num_patches * self.pixel_dim)
        return z

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, T, C, H, W)`` or ``(B, C, H, W)`` into ``(B, [T,] P, D_pix)``."""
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
            out = self.model.encode({'pixels': pixels}, emb_keys=[])
        emb = out['pixels_emb'].float()
        return emb.squeeze(1) if squeeze_t else emb

    @torch.no_grad()
    def predict_one_step(
        self, z_history: torch.Tensor, action_history: torch.Tensor
    ) -> torch.Tensor:
        """Predict next patch latent ``(B, P, D_pix)`` using available ``1..history_size`` steps."""
        self._ensure_eval()
        if z_history.ndim == 3:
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
            act_enc = self.model.extra_encoders['action']
            act_emb = act_enc(act_ctx)
            act_tiled = act_emb.unsqueeze(2).expand(-1, -1, z_ctx.shape[2], -1)
            emb = torch.cat([z_ctx, act_tiled], dim=-1)
            preds = self.model.predict(emb)
        return preds[:, -1, :, : self.pixel_dim].float()

    def latent_distance(
        self, z_a: torch.Tensor, z_b: torch.Tensor
    ) -> torch.Tensor:
        """Flatten ``(..., P, D_pix)`` and compute L2 distance along the flattened axis."""
        fa = self._flatten_patches(z_a).float()
        fb = self._flatten_patches(z_b).float()
        return torch.linalg.vector_norm(fa - fb, ord=2, dim=-1)

    def cosine_distance(
        self, z_a: torch.Tensor, z_b: torch.Tensor
    ) -> torch.Tensor:
        """Flatten ``(..., P, D_pix)`` and compute cosine distance ``1 - cos(z_a, z_b)``."""
        fa = self._flatten_patches(z_a).float()
        fb = self._flatten_patches(z_b).float()
        return 1.0 - F.cosine_similarity(fa, fb, dim=-1)

    @torch.no_grad()
    def plan_cem(
        self,
        info_dict: dict[str, Any],
        solver: Any,
        init_action: torch.Tensor | None = None,
        compute_z_hat: bool = True,
    ) -> dict[str, Any]:
        """Run CEMSolver and mean-plan rollout while clearing PreJEPA caches across calls."""
        self._ensure_eval()
        self.clear_rollout_caches()

        work_info = dict(info_dict)
        if 'pixels' in work_info and torch.is_tensor(work_info['pixels']):
            bsz, h_init = work_info['pixels'].shape[:2]
            if 'id' not in work_info or not torch.is_tensor(work_info['id']):
                work_info['id'] = (
                    torch.arange(bsz, dtype=torch.long)
                    .unsqueeze(1)
                    .expand(bsz, h_init)
                    .clone()
                )
            if 'step_idx' not in work_info or not torch.is_tensor(
                work_info['step_idx']
            ):
                work_info['step_idx'] = torch.zeros(
                    bsz, h_init, dtype=torch.long
                )

        orig_get_cost = self.model.get_cost
        chunk_sz = self.cost_chunk_size
        if chunk_sz is not None and chunk_sz > 0:

            def _chunked_get_cost(
                info_c: dict[str, Any], action_candidates: torch.Tensor
            ) -> torch.Tensor:
                n_cands = action_candidates.shape[1]
                if n_cands <= chunk_sz:
                    return orig_get_cost(info_c, action_candidates)
                parts = []
                prev_cs: int | None = None
                for s0 in range(0, n_cands, chunk_sz):
                    s1 = min(s0 + chunk_sz, n_cands)
                    cur_cs = s1 - s0
                    if prev_cs is not None and cur_cs != prev_cs:
                        self.clear_rollout_caches()
                    prev_cs = cur_cs
                    sub_info = {
                        k: (
                            v[:, s0:s1]
                            if torch.is_tensor(v)
                            and v.ndim >= 2
                            and v.shape[1] == n_cands
                            else v
                        )
                        for k, v in info_c.items()
                    }
                    parts.append(
                        orig_get_cost(sub_info, action_candidates[:, s0:s1])
                    )
                return torch.cat(parts, dim=1)

            self.model.get_cost = _chunked_get_cost

        try:
            with self._autocast_ctx():
                outputs = solver(work_info, init_action=init_action)
        finally:
            self.model.get_cost = orig_get_cost

        # Clear S=num_samples cache before running S=1 mean-plan rollout.
        self.clear_rollout_caches()

        if compute_z_hat and 'actions' in outputs and 'pixels' in work_info:
            actions = outputs['actions']
            h_init = work_info['pixels'].shape[1]
            rollout_info: dict[str, Any] = {}
            for k, v in work_info.items():
                if torch.is_tensor(v):
                    rollout_info[k] = v.to(self.device).unsqueeze(1)
            action_seq = actions.unsqueeze(1).to(self.device)
            with self._autocast_ctx():
                rollout_out = self.model.rollout(rollout_info, action_seq)
            pred_pix = (
                rollout_out['predicted_pixels_emb'][:, 0]
                .detach()
                .float()
                .cpu()
            )
            outputs['z_init'] = pred_pix[:, :h_init, ...]
            outputs['z_hat_plan'] = pred_pix[:, h_init:, ...]
            self.clear_rollout_caches()

        return outputs


def load_world_model_adapter(
    model_name: str,
    env_key: str = 'pusht',
    *,
    dtype: torch.dtype | str = torch.float16,
    device: str | torch.device = 'cuda',
    history_size: int = 3,
    action_block: int = 5,
    cache_dir: str | Path | None = None,
) -> WorldModelAdapter:
    """Load a world model checkpoint and wrap it in ``LeWMAdapter`` or ``DINOWMAdapter``."""
    import stable_worldmodel as swm

    key = str(model_name).lower()
    env_k = str(env_key).lower()
    if key == 'lewm':
        if env_k not in ('pusht', 'reacher'):
            raise ValueError(f'Unsupported env_key {env_key!r} for lewm')
        ckpt_root = Path(
            swm.data.utils.get_cache_dir(
                str(cache_dir) if cache_dir is not None else None,
                sub_folder='checkpoints',
            )
        )
        obj_path = ckpt_root / env_k / 'lewm_object.ckpt'
        if obj_path.exists():
            model = swm.policy.AutoCostModel(
                f'{env_k}/lewm',
                cache_dir=str(cache_dir) if cache_dir is not None else None,
            )
        else:
            model = swm.wm.utils.load_pretrained(
                f'quentinll/lewm-{env_k}',
                cache_dir=str(cache_dir) if cache_dir is not None else None,
            )
        return LeWMAdapter(
            model=model,
            history_size=history_size,
            action_block=action_block,
            dtype=dtype,
            device=device,
        )

    if key in ('dinowm_noprop', 'dinowm'):
        if env_k != 'pusht':
            raise ValueError(
                f'dinowm_noprop is scoped to pusht in Phase 6, got {env_key!r}'
            )
        patch_prejepa_unpickle()
        ensure_dinowm_noprop_checkpoint(env_key=env_k, cache_dir=cache_dir)
        model = swm.policy.AutoCostModel(
            f'{env_k}/dinowm_noprop',
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
        return DINOWMAdapter(
            model=model,
            history_size=history_size,
            action_block=action_block,
            dtype=dtype,
            device=device,
        )

    raise ValueError(
        f"Unsupported model_name {model_name!r}; expected 'lewm' or 'dinowm_noprop'"
    )
