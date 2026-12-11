"""Instrumented WorldModelPolicy, online goal generation, and Parquet/JSON logging."""

from __future__ import annotations

import json
import subprocess
import time
from collections import deque
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torchvision.transforms import v2 as transforms
import stable_pretraining as spt
import stable_worldmodel as swm
from stable_worldmodel.policy import PlanConfig, WorldModelPolicy

from src.adapters import WorldModelAdapter
from src.signals import (
    compute_elite_std,
    compute_s_1step,
    compute_s_cos,
    compute_s_plan_raw,
    compute_sigreg_shell_drift,
)


STEP_PARQUET_SCHEMA = pa.schema(
    [
        ('env_name', pa.string()),
        ('seed', pa.int64()),
        ('env_idx', pa.int64()),
        ('episode_idx', pa.int64()),
        ('step_idx', pa.int64()),
        ('active', pa.bool_()),
        ('replanned', pa.bool_()),
        ('steps_since_replan', pa.int64()),
        ('cem_calls_cum', pa.int64()),
        ('pred_passes_cum', pa.int64()),
        ('s_1step', pa.float64()),
        ('s_plan_raw', pa.float64()),
        ('s_cos', pa.float64()),
        ('r_t', pa.float64()),
        ('z_norm', pa.float64()),
        ('elite_std', pa.float64()),
        ('cem_solve_ms', pa.float64()),
        ('reward', pa.float64()),
        ('terminated', pa.bool_()),
        ('truncated', pa.bool_()),
        ('success', pa.bool_()),
    ]
)


class ActionStandardScaler:
    """Z-score action scaler compatible with ``WorldModelPolicy`` ``process['action']``."""

    def __init__(
        self,
        mean: Sequence[float] | np.ndarray,
        std: Sequence[float] | np.ndarray,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        if np.any(self.std <= 0):
            raise ValueError(
                f'action_std must be strictly positive, got {self.std.tolist()}'
            )

    def transform(
        self, x: np.ndarray | torch.Tensor
    ) -> np.ndarray | torch.Tensor:
        """Map raw environment actions into normalized world-model space."""
        if torch.is_tensor(x):
            mean = torch.as_tensor(self.mean, dtype=x.dtype, device=x.device)
            std = torch.as_tensor(self.std, dtype=x.dtype, device=x.device)
            return (x - mean) / std
        arr = np.asarray(x, dtype=np.float32)
        return ((arr - self.mean) / self.std).astype(arr.dtype, copy=False)

    def inverse_transform(
        self, x: np.ndarray | torch.Tensor
    ) -> np.ndarray | torch.Tensor:
        """Map normalized CEM actions back into raw environment action bounds."""
        if torch.is_tensor(x):
            mean = torch.as_tensor(self.mean, dtype=x.dtype, device=x.device)
            std = torch.as_tensor(self.std, dtype=x.dtype, device=x.device)
            return x * std + mean
        arr = np.asarray(x, dtype=np.float32)
        return (arr * self.std + self.mean).astype(arr.dtype, copy=False)


def build_action_scaler(
    mean: Sequence[float] | np.ndarray,
    std: Sequence[float] | np.ndarray,
) -> ActionStandardScaler:
    """Construct an ``ActionStandardScaler`` for ``process['action']``."""
    return ActionStandardScaler(mean=mean, std=std)


def build_imagenet_transform(img_size: int = 224) -> transforms.Compose:
    """Build the standard ImageNet pixel/goal transform used by LeWM eval."""
    return transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=img_size),
        ]
    )


def _resize_if_needed(img: np.ndarray, h: int, w: int) -> np.ndarray:
    if img.shape[:2] == (h, w):
        return img
    from PIL import Image

    return np.array(Image.fromarray(img).resize((w, h), Image.BILINEAR))


def generate_online_goals(
    world: swm.World,
    goal_offset_steps: int = 25,
    seed: int = 42,
    mode: str = 'online_rollout',
) -> dict[str, np.ndarray]:
    """Populate reachable ``goal`` images in ``world.infos`` without HDF5 datasets.

    Supported modes:
      - ``env_default``: Uses the environment's reset-generated ``goal``.
      - ``online_rollout``: Rolls out ``goal_offset_steps`` moderate correlated
        actions (used for Reacher; keeps ``qpos`` reachable within ``eval_budget``
        without ``2*pi`` wrapping) and syncs PushT ``goal_pose``.
      - ``online_pusht_near_block``: Moves PushT agent near the block, rolls out
        ``goal_offset_steps`` expert-magnitude actions interacting with the block,
        and syncs ``goal_pose`` with ``goal_state`` so the green target outline
        matches the goal image.
    """
    n_envs = world.num_envs
    h, w = world.infos['pixels'].shape[2:4]

    if mode == 'env_default':
        if 'goal' not in world.infos:
            raise RuntimeError(
                "eval_goal_mode='env_default' requested, but env did not "
                "produce 'goal' on reset(). Use 'online_rollout' for Reacher."
            )
        return {'goal': world.infos['goal'].copy()}

    if mode not in ('online_rollout', 'online_pusht_near_block'):
        raise ValueError(
            f'Unsupported eval_goal_mode {mode!r}; expected '
            "'online_rollout', 'online_pusht_near_block', or 'env_default'."
        )

    goals = np.zeros((n_envs, 1, h, w, 3), dtype=np.uint8)
    rng = np.random.default_rng(seed)

    for i in range(n_envs):
        raw = world.envs.envs[i].unwrapped

        if hasattr(raw, '_set_state') and hasattr(raw, '_set_goal_state'):
            if mode == 'online_pusht_near_block':
                # Approach block so s0 starts near interaction range (expert-like).
                for _ in range(15):
                    bp = np.array((raw.block.position.x, raw.block.position.y))
                    ap = np.array((raw.agent.position.x, raw.agent.position.y))
                    approach = np.clip(
                        (bp - ap) / raw.action_scale, -0.35, 0.35
                    ).astype(raw.action_space.dtype)
                    raw.step(approach)
                state_0 = raw._get_obs().copy()
                for _ in range(goal_offset_steps):
                    bp = np.array((raw.block.position.x, raw.block.position.y))
                    ap = np.array((raw.agent.position.x, raw.agent.position.y))
                    act = np.clip(
                        (bp - ap) / raw.action_scale
                        + rng.normal(0.0, 0.15, size=raw.action_space.shape),
                        -0.4,
                        0.4,
                    ).astype(raw.action_space.dtype)
                    raw.step(act)
            else:
                state_0 = raw._get_obs().copy()
                act_seq = np.clip(
                    np.cumsum(
                        rng.normal(
                            0.0,
                            0.35,
                            size=(goal_offset_steps, *raw.action_space.shape),
                        ),
                        axis=0,
                    ),
                    raw.action_space.low,
                    raw.action_space.high,
                ).astype(raw.action_space.dtype)
                for act in act_seq:
                    raw.step(act)

            goal_state = raw._get_obs().copy()
            raw._set_goal_state(goal_state)
            raw.goal_pose = np.array(
                [goal_state[2], goal_state[3], goal_state[4]], dtype=np.float64
            )
            goal_img = _resize_if_needed(raw.render(), h, w)
            raw._set_state(state_0)
            raw._set_goal_state(goal_state)
            raw._goal = goal_img
            goals[i, 0] = goal_img
            world.infos['pixels'][i, 0] = _resize_if_needed(raw.render(), h, w)
            if 'state' in world.infos:
                world.infos['state'][i, 0] = state_0
            if 'proprio' in world.infos:
                world.infos['proprio'][i, 0] = np.concatenate(
                    (state_0[:2], state_0[-2:])
                )
            if 'goal_state' in world.infos:
                world.infos['goal_state'][i, 0] = goal_state
        elif hasattr(raw, 'set_state') and hasattr(raw, 'set_target_qpos'):
            # Moderate actions avoid multi-revolution qpos wrapping over 25 steps.
            act_seq = np.clip(
                np.cumsum(
                    rng.normal(
                        0.0,
                        0.18,
                        size=(goal_offset_steps, *raw.action_space.shape),
                    ),
                    axis=0,
                ),
                -0.5,
                0.5,
            ).astype(raw.action_space.dtype)
            qpos_0 = np.copy(raw.env.physics.data.qpos)
            qvel_0 = np.copy(raw.env.physics.data.qvel)
            for act in act_seq:
                raw.step(act)
            goal_qpos = np.copy(raw.env.physics.data.qpos)
            goal_img = raw.render(width=w, height=h)
            raw.set_state(qpos_0, qvel_0)
            raw.set_target_qpos(goal_qpos)
            raw._cumulative_reward = 0
            goals[i, 0] = goal_img
            world.infos['pixels'][i, 0] = raw.render(width=w, height=h)
            if 'qpos' in world.infos:
                world.infos['qpos'][i, 0] = qpos_0
            if 'qvel' in world.infos:
                world.infos['qvel'][i, 0] = qvel_0
            if 'observation' in world.infos:
                obs = raw.env.task.get_observation(raw.env.physics)
                world.infos['observation'][i, 0] = raw._obs_to_array(obs)
        else:
            raise TypeError(
                f'Unsupported unwrapped env type {type(raw).__name__} for {mode}.'
            )

    world.infos['goal'] = goals
    snapshot = {'goal': goals.copy()}
    if 'goal_state' in world.infos:
        snapshot['goal_state'] = world.infos['goal_state'].copy()
    return snapshot


def write_steps_parquet(
    records: list[dict[str, Any]], path: str | Path
) -> Path:
    """Write step-level instrumentation records to a Parquet file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        empty_cols = {
            field.name: pa.array([], type=field.type)
            for field in STEP_PARQUET_SCHEMA
        }
        table = pa.table(empty_cols, schema=STEP_PARQUET_SCHEMA)
    else:
        table = pa.Table.from_pylist(records, schema=STEP_PARQUET_SCHEMA)
    pq.write_table(table, out_path)
    return out_path


def write_run_meta(meta: dict[str, Any], path: str | Path) -> Path:
    """Write run metadata JSON with environment/git provenance."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(meta)
    payload.setdefault(
        'timestamp_utc', datetime.now(timezone.utc).isoformat()
    )
    payload.setdefault('torch_version', torch.__version__)
    payload.setdefault('cuda_available', torch.cuda.is_available())
    if torch.cuda.is_available():
        payload.setdefault('gpu_name', torch.cuda.get_device_name(0))
    try:
        git_sha = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            cwd=str(Path(__file__).resolve().parent.parent),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        payload.setdefault('git_commit', git_sha)
    except Exception:
        payload.setdefault('git_commit', None)
    out_path.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    return out_path


def _infer_env_name(env: Any) -> str:
    envs = getattr(env, 'envs', None)
    if envs:
        spec = getattr(envs[0], 'spec', None)
        if spec is not None and getattr(spec, 'id', None):
            return str(spec.id)
    spec = getattr(env, 'spec', None)
    if spec is not None and getattr(spec, 'id', None):
        return str(spec.id)
    return 'unknown'


class InstrumentedWorldModelPolicy(WorldModelPolicy):
    """WorldModelPolicy with masked CEM replanning and per-step surprise logging."""

    def __init__(
        self,
        adapter: WorldModelAdapter,
        solver: Any,
        config: PlanConfig,
        process: dict[str, Any] | None = None,
        transform: dict[str, Any] | None = None,
        env_name: str | None = None,
        episode_seeds: Sequence[int] | None = None,
        episode_id_offset: int = 0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            solver=solver,
            config=config,
            process=process,
            transform=transform,
            **kwargs,
        )
        self.adapter = adapter
        self._env_name: str | None = env_name
        self._default_episode_seeds: list[int] | None = (
            [int(s) for s in episode_seeds]
            if episode_seeds is not None
            else None
        )
        self._default_episode_id_offset: int = int(episode_id_offset)

        self.cached_actions: list[deque[torch.Tensor]] | None = None
        self.cached_z_hat: torch.Tensor | None = None
        self.steps_since_replan: np.ndarray | None = None
        self.active_mask: np.ndarray | None = None
        self.cem_calls_cum: np.ndarray | None = None
        self.pred_passes_cum: np.ndarray | None = None

        self._env_step_idx: np.ndarray | None = None
        self._episode_idx: np.ndarray | None = None
        self._episode_seeds: np.ndarray | None = None
        self._next_episode_id: int = 0
        self._z_history: list[deque[torch.Tensor]] = []
        self._act_block_history: list[deque[torch.Tensor]] = []
        self._pending_block_actions: list[list[torch.Tensor]] = []
        self._plan_block_offset: np.ndarray | None = None
        self._last_elite_std: np.ndarray | None = None
        self._records: list[dict[str, Any]] = []

    def set_env(self, env: Any) -> None:
        """Configure buffers and instrumentation counters for ``env``."""
        super().set_env(env)
        self.cached_actions = self._action_buffer
        self.reset_tracking()

    def reset_tracking(
        self,
        clear_records: bool = True,
        episode_seeds: Sequence[int] | None = None,
        episode_id_offset: int | None = None,
        env_name: str | None = None,
    ) -> None:
        """Reset all per-env instrumentation state before a new rollout."""
        n_envs = getattr(self.env, 'num_envs', 1)
        if env_name is not None:
            self._env_name = str(env_name)
        elif self._env_name is None:
            self._env_name = _infer_env_name(self.env)

        id_offset = (
            int(episode_id_offset)
            if episode_id_offset is not None
            else self._default_episode_id_offset
        )

        if episode_seeds is not None:
            seeds_arr = np.asarray(episode_seeds, dtype=np.int64)
        elif self._default_episode_seeds is not None:
            seeds_arr = np.asarray(self._default_episode_seeds, dtype=np.int64)
        elif hasattr(self.env, 'seeds') and len(self.env.seeds) == n_envs:
            seeds_arr = np.asarray(self.env.seeds, dtype=np.int64).copy()
        else:
            seeds_arr = np.full(n_envs, -1, dtype=np.int64)

        if len(seeds_arr) != n_envs:
            raise ValueError(
                f'Expected {n_envs} episode_seeds, got {len(seeds_arr)}'
            )

        self._next_init = None
        if self._action_buffer is not None:
            for buf in self._action_buffer:
                buf.clear()
        self.cached_actions = self._action_buffer
        self.cached_z_hat = torch.full(
            (n_envs, self.cfg.horizon, self.adapter.embed_dim),
            float('nan'),
            dtype=torch.float32,
        )
        self.steps_since_replan = np.zeros(n_envs, dtype=np.int64)
        self.active_mask = np.ones(n_envs, dtype=bool)
        self.cem_calls_cum = np.zeros(n_envs, dtype=np.int64)
        self.pred_passes_cum = np.zeros(n_envs, dtype=np.int64)

        self._env_step_idx = np.zeros(n_envs, dtype=np.int64)
        self._episode_idx = id_offset + np.arange(n_envs, dtype=np.int64)
        self._episode_seeds = seeds_arr
        self._next_episode_id = id_offset + n_envs
        self._z_history = [
            deque(maxlen=self.adapter.history_size) for _ in range(n_envs)
        ]
        self._act_block_history = [
            deque(maxlen=self.adapter.history_size) for _ in range(n_envs)
        ]
        self._pending_block_actions = [[] for _ in range(n_envs)]
        self._plan_block_offset = np.zeros(n_envs, dtype=np.int64)
        self._last_elite_std = np.full(n_envs, float('nan'), dtype=np.float64)
        if clear_records:
            self._records = []

    def _reset_env_slot(self, env_idx: int) -> None:
        """Reset a single env slot upon auto-reset (``_needs_flush``)."""
        if self._action_buffer is not None:
            self._action_buffer[env_idx].clear()
        if self._next_init is not None:
            self._next_init[env_idx] = 0
        if self.cached_z_hat is not None:
            self.cached_z_hat[env_idx].fill_(float('nan'))
        self.steps_since_replan[env_idx] = 0
        self.active_mask[env_idx] = True
        self._env_step_idx[env_idx] = 0
        self._episode_idx[env_idx] = self._next_episode_id
        self._next_episode_id += 1
        if (
            self._episode_seeds is not None
            and hasattr(self.env, 'seeds')
            and len(self.env.seeds) > env_idx
        ):
            self._episode_seeds[env_idx] = int(self.env.seeds[env_idx])
        self._z_history[env_idx].clear()
        self._act_block_history[env_idx].clear()
        self._pending_block_actions[env_idx].clear()
        self._plan_block_offset[env_idx] = 0
        self._last_elite_std[env_idx] = float('nan')

    @property
    def records(self) -> list[dict[str, Any]]:
        """Collected per-step telemetry dictionaries."""
        return self._records

    def get_action(self, info_dict: dict, **kwargs: Any) -> np.ndarray:
        """Select actions with masked CEM replanning and log step surprise signals."""
        assert hasattr(self, 'env') and self.env is not None, (
            'Environment not set for the policy'
        )
        raw_reward = info_dict.get('reward')
        raw_terminated = info_dict.get('terminated')
        raw_truncated = info_dict.get('truncated')

        prepared = self._prepare_info(info_dict)
        n_envs = self.env.num_envs

        needs_flush = prepared.pop('_needs_flush', None)
        if needs_flush is not None:
            for i in range(n_envs):
                if needs_flush[i]:
                    self._reset_env_slot(i)

        term_arr = (
            np.asarray(raw_terminated, dtype=bool).reshape(n_envs)
            if raw_terminated is not None
            else np.zeros(n_envs, dtype=bool)
        )
        trunc_arr = (
            np.asarray(raw_truncated, dtype=bool).reshape(n_envs)
            if raw_truncated is not None
            else np.zeros(n_envs, dtype=bool)
        )
        rew_arr = (
            np.asarray(raw_reward, dtype=np.float64).reshape(n_envs)
            if raw_reward is not None
            else np.full(n_envs, float('nan'), dtype=np.float64)
        )

        # Latch inactive status for terminated/truncated envs so zero CEM calls run.
        self.active_mask &= ~(term_arr | trunc_arr)
        active_indices = [i for i in range(n_envs) if self.active_mask[i]]

        action_dim = self.env.single_action_space.shape[-1]
        action = torch.full((n_envs, action_dim), float('nan'))

        if not active_indices:
            action = action.reshape(*self.env.action_space.shape).float().numpy()
            if 'action' in self.process:
                action = self.process['action'].inverse_transform(action)
            return action

        # 1. Encode active observations once and compute shell drift.
        act_tensor = torch.as_tensor(active_indices, dtype=torch.long)
        pixels_act = prepared['pixels'][act_tensor]  # (N_act, T, C, H, W)
        z_act = self.adapter.encode(pixels_act)[:, -1, :].cpu()  # (N_act, D)
        z_norms = torch.linalg.vector_norm(z_act, ord=2, dim=-1)
        r_t_vals = compute_sigreg_shell_drift(z_act)

        z_by_env: dict[int, torch.Tensor] = {}
        z_norm_by_env: dict[int, float] = {}
        r_t_by_env: dict[int, float] = {}
        for row, env_i in enumerate(active_indices):
            z_by_env[env_i] = z_act[row]
            z_norm_by_env[env_i] = float(z_norms[row].item())
            r_t_by_env[env_i] = float(r_t_vals[row].item())

        # 2. Compute 1-step and plan surprise at t > 0 block boundaries (NaN at t=0).
        s_1step_by_env = {i: float('nan') for i in active_indices}
        s_plan_by_env = {i: float('nan') for i in active_indices}
        s_cos_by_env = {i: float('nan') for i in active_indices}

        for env_i in active_indices:
            step_i = int(self._env_step_idx[env_i])
            z_now_i = z_by_env[env_i]
            if step_i == 0:
                self._z_history[env_i].append(z_now_i)
                continue

            if len(self._pending_block_actions[env_i]) == self.cfg.action_block:
                act_block_i = torch.cat(
                    self._pending_block_actions[env_i], dim=-1
                )
                self._pending_block_actions[env_i].clear()
                self._act_block_history[env_i].append(act_block_i)

                z_hist = torch.stack(
                    list(self._z_history[env_i]), dim=0
                ).unsqueeze(0)
                act_hist = torch.stack(
                    list(self._act_block_history[env_i]), dim=0
                ).unsqueeze(0)
                z_hat_1step = (
                    self.adapter.predict_one_step(z_hist, act_hist)
                    .squeeze(0)
                    .cpu()
                )
                self.pred_passes_cum[env_i] += 1

                s_1step_by_env[env_i] = float(
                    compute_s_1step(z_now_i, z_hat_1step).item()
                )
                s_cos_by_env[env_i] = float(
                    compute_s_cos(z_now_i, z_hat_1step).item()
                )

                plan_off = int(self._plan_block_offset[env_i])
                if plan_off < self.cached_z_hat.shape[1]:
                    z_hat_plan_i = self.cached_z_hat[env_i, plan_off]
                    if not torch.isnan(z_hat_plan_i).any():
                        s_plan_by_env[env_i] = float(
                            compute_s_plan_raw(z_now_i, z_hat_plan_i).item()
                        )
                self._plan_block_offset[env_i] += 1
                self._z_history[env_i].append(z_now_i)

        # 3. Masked sub-batch CEM replanning ONLY for active envs with empty buffers.
        replan_idx = [
            i for i in active_indices if len(self._action_buffer[i]) == 0
        ]
        replanned_set = set(replan_idx)
        cem_solve_ms_by_env = {i: float('nan') for i in active_indices}

        if replan_idx:
            idx_tensor = torch.as_tensor(replan_idx, dtype=torch.long)
            sliced: dict[str, Any] = {}
            for k, v in prepared.items():
                if torch.is_tensor(v):
                    sliced[k] = v[idx_tensor]
                elif isinstance(v, np.ndarray):
                    sliced[k] = v[replan_idx]
                elif isinstance(v, list):
                    sliced[k] = [v[i] for i in replan_idx]
                else:
                    sliced[k] = v

            sliced_init = (
                self._next_init[idx_tensor]
                if self._next_init is not None
                else None
            )

            t0 = time.perf_counter()
            outputs = self.adapter.plan_cem(
                sliced, solver=self.solver, init_action=sliced_init
            )
            solve_ms = (time.perf_counter() - t0) * 1000.0
            per_env_ms = solve_ms / max(1, len(replan_idx))

            actions = outputs['actions']
            keep_horizon = self.cfg.receding_horizon
            plan = actions[:, :keep_horizon]
            rest = actions[:, keep_horizon:]

            if self.cfg.warm_start and rest.shape[1] > 0:
                if self._next_init is None:
                    self._next_init = torch.zeros(
                        n_envs, rest.shape[1], rest.shape[2], dtype=rest.dtype
                    )
                self._next_init[idx_tensor] = rest
            elif not self.cfg.warm_start:
                self._next_init = None

            plan = plan.reshape(
                len(replan_idx), self.flatten_receding_horizon, -1
            )

            z_hat_plan = outputs.get('z_hat_plan')
            elite_stds = (
                compute_elite_std(outputs['var'][-1])
                if 'var' in outputs and outputs['var']
                else None
            )
            pred_passes_per_cem = int(
                getattr(self.solver, 'num_samples', 0)
                * getattr(self.solver, 'n_steps', 0)
                * self.cfg.horizon
            )

            for row, env_i in enumerate(replan_idx):
                self._action_buffer[env_i].extend(plan[row])
                if z_hat_plan is not None:
                    self.cached_z_hat[env_i] = z_hat_plan[row]
                self._plan_block_offset[env_i] = 0
                self.steps_since_replan[env_i] = 0
                self.cem_calls_cum[env_i] += 1
                self.pred_passes_cum[env_i] += pred_passes_per_cem
                cem_solve_ms_by_env[env_i] = per_env_ms
                if elite_stds is not None:
                    self._last_elite_std[env_i] = float(elite_stds[row].item())

        for env_i in active_indices:
            if env_i not in replanned_set:
                self.steps_since_replan[env_i] += 1

        # 4. Pop actions and append telemetry records for active envs.
        env_name_val = str(self._env_name or 'unknown')
        for env_i in active_indices:
            act_t = self._action_buffer[env_i].popleft()
            action[env_i] = act_t
            self._pending_block_actions[env_i].append(act_t.detach().cpu())

            seed_val = (
                int(self._episode_seeds[env_i])
                if self._episode_seeds is not None
                else -1
            )
            self._records.append(
                {
                    'env_name': env_name_val,
                    'seed': seed_val,
                    'env_idx': int(env_i),
                    'episode_idx': int(self._episode_idx[env_i]),
                    'step_idx': int(self._env_step_idx[env_i]),
                    'active': True,
                    'replanned': env_i in replanned_set,
                    'steps_since_replan': int(self.steps_since_replan[env_i]),
                    'cem_calls_cum': int(self.cem_calls_cum[env_i]),
                    'pred_passes_cum': int(self.pred_passes_cum[env_i]),
                    's_1step': s_1step_by_env[env_i],
                    's_plan_raw': s_plan_by_env[env_i],
                    's_cos': s_cos_by_env[env_i],
                    'r_t': r_t_by_env[env_i],
                    'z_norm': z_norm_by_env[env_i],
                    'elite_std': float(self._last_elite_std[env_i]),
                    'cem_solve_ms': cem_solve_ms_by_env[env_i],
                    'reward': float(rew_arr[env_i]),
                    'terminated': bool(term_arr[env_i]),
                    'truncated': bool(trunc_arr[env_i]),
                    'success': bool(term_arr[env_i]),
                }
            )
            self._env_step_idx[env_i] += 1

        action = action.reshape(*self.env.action_space.shape)
        action = action.float().numpy()

        if 'action' in self.process:
            action = self.process['action'].inverse_transform(action)

        return action

    def save_artifacts(
        self,
        output_dir: str | Path,
        run_meta: dict[str, Any] | None = None,
        parquet_name: str = 'steps.parquet',
        meta_name: str = 'run_meta.json',
    ) -> tuple[Path, Path]:
        """Persist step telemetry Parquet and run metadata JSON."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = write_steps_parquet(self._records, out_dir / parquet_name)
        meta = dict(run_meta or {})
        meta.setdefault('num_steps_logged', len(self._records))
        meta.setdefault(
            'cem_calls_total',
            int(self.cem_calls_cum.sum()) if self.cem_calls_cum is not None else 0,
        )
        meta.setdefault(
            'pred_passes_total',
            int(self.pred_passes_cum.sum())
            if self.pred_passes_cum is not None
            else 0,
        )
        meta_path = write_run_meta(meta, out_dir / meta_name)
        return parquet_path, meta_path
