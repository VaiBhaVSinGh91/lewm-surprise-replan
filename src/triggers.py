"""Pluggable macro-step replanning trigger strategies for Phase 4 (H3)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np


class TriggerStrategy(ABC):
    """Abstract base class for macro-step replanning triggers."""

    name: str
    k_max: int

    def __init__(self, name: str, k_max: int = 5) -> None:
        self.name = str(name)
        self.k_max = max(1, int(k_max))

    def reset(
        self, n_envs: int, episode_seeds: Sequence[int] | None = None
    ) -> None:
        """Reset trigger state across ``n_envs`` environments."""
        for i in range(n_envs):
            seed_i = int(episode_seeds[i]) if episode_seeds is not None else None
            self.reset_env(i, episode_seed=seed_i)

    def reset_env(
        self, env_idx: int, episode_seed: int | None = None
    ) -> None:
        """Reset trigger state for a single environment slot."""

    @abstractmethod
    def should_replan(
        self,
        env_idx: int,
        *,
        plan_age: int,
        step_idx: int,
        macro_step: int,
        signals: dict[str, float],
    ) -> bool:
        """Return True if ``env_idx`` should replan at the current macro-step."""


class FixedIntervalTrigger(TriggerStrategy):
    """Baseline fixed-interval replanning every ``k`` macro-steps."""

    def __init__(self, k: int = 5, k_max: int | None = None) -> None:
        self.k = max(1, int(k))
        ceiling = int(k_max) if k_max is not None else self.k
        super().__init__(name=f'fixed_k_{self.k}', k_max=ceiling)

    def should_replan(
        self,
        env_idx: int,
        *,
        plan_age: int,
        step_idx: int,
        macro_step: int,
        signals: dict[str, float],
    ) -> bool:
        return int(plan_age) >= min(self.k, self.k_max)


class RandomMatchedTrigger(TriggerStrategy):
    """Bernoulli random replanning with probability ``p`` using isolated NumPy RNG."""

    def __init__(
        self, p: float, trigger_seed: int = 777, k_max: int = 5
    ) -> None:
        self.p = float(p)
        if not 0.0 <= self.p <= 1.0:
            raise ValueError(f'p must be in [0, 1], got {self.p}')
        self.trigger_seed = int(trigger_seed)
        super().__init__(name=f'random_p_{self.p:.3f}', k_max=k_max)
        self._rngs: dict[int, np.random.Generator] = {}

    def reset_env(
        self, env_idx: int, episode_seed: int | None = None
    ) -> None:
        ep = abs(int(episode_seed)) if episode_seed is not None else int(env_idx)
        seq = np.random.SeedSequence([ep, abs(self.trigger_seed)])
        self._rngs[int(env_idx)] = np.random.default_rng(seq)

    def should_replan(
        self,
        env_idx: int,
        *,
        plan_age: int,
        step_idx: int,
        macro_step: int,
        signals: dict[str, float],
    ) -> bool:
        if int(plan_age) >= self.k_max:
            return True
        idx = int(env_idx)
        if idx not in self._rngs:
            self.reset_env(idx, episode_seed=idx)
        return bool(self._rngs[idx].random() < self.p)


class PlannerCostTrigger(TriggerStrategy):
    """Trigger replanning when CEM planner uncertainty/cost exceeds ``threshold``."""

    def __init__(
        self,
        threshold: float,
        metric: str = 'elite_std',
        k_max: int = 5,
    ) -> None:
        if metric not in ('elite_std', 'delta_goal_cost'):
            raise ValueError(
                f"metric must be 'elite_std' or 'delta_goal_cost', got {metric!r}"
            )
        self.threshold = float(threshold)
        self.metric = str(metric)
        super().__init__(
            name=f'planner_{self.metric}_{self.threshold:.4g}', k_max=k_max
        )

    def should_replan(
        self,
        env_idx: int,
        *,
        plan_age: int,
        step_idx: int,
        macro_step: int,
        signals: dict[str, float],
    ) -> bool:
        if int(plan_age) >= self.k_max:
            return True
        val = signals.get(self.metric, float('nan'))
        if val is None or math.isnan(float(val)):
            return False
        return bool(float(val) > self.threshold)


class FixedSurpriseTrigger(TriggerStrategy):
    """Trigger replanning when surprise signal exceeds fixed ``threshold``."""

    def __init__(
        self,
        threshold: float,
        signal: str = 's_1step',
        k_max: int = 5,
        age_medians: dict[int, float] | None = None,
    ) -> None:
        if signal not in ('s_1step', 's_plan_norm', 's_plan_raw'):
            raise ValueError(
                f"signal must be 's_1step', 's_plan_norm', or 's_plan_raw', got {signal!r}"
            )
        self.threshold = float(threshold)
        self.signal = str(signal)
        self.age_medians = dict(age_medians) if age_medians is not None else None
        super().__init__(
            name=f'surprise_{self.signal}_{self.threshold:.4g}', k_max=k_max
        )

    def should_replan(
        self,
        env_idx: int,
        *,
        plan_age: int,
        step_idx: int,
        macro_step: int,
        signals: dict[str, float],
    ) -> bool:
        if int(plan_age) >= self.k_max:
            return True
        if self.signal == 's_plan_norm':
            val = signals.get('s_plan_norm', float('nan'))
            if (val is None or math.isnan(float(val))) and self.age_medians is not None:
                raw = signals.get('s_plan_raw', float('nan'))
                if raw is not None and not math.isnan(float(raw)):
                    denom = max(float(self.age_medians.get(int(plan_age), 1.0)), 1e-8)
                    val = float(raw) / denom
        else:
            val = signals.get(self.signal, float('nan'))

        if val is None or math.isnan(float(val)):
            return False
        return bool(float(val) > self.threshold)


class AdaRePTrigger(TriggerStrategy):
    """AdaReP (arXiv:2606.23079) exponential sensitivity-adaptive threshold trigger.

    Maintains per-env EMA estimates of prediction deviation ``d_bar_t`` and local
    sensitivity proxy ``L_hat_{t-1} = ||z_t - z_{t-1}||_2 / (||a_{t-1}||_2 + gamma)``,
    computing:
        ``eps_t = epsilon_0 * exp(-alpha_delta * d_bar_t) * exp(-alpha_L * L_bar_{t-1})``
    and triggering replanning if ``deviation > eps_t`` (or ``plan_age >= k_max``).
    Note: ``ema_beta`` is explicitly configurable/validated on disjoint validation seeds.
    """

    def __init__(
        self,
        epsilon_0: float,
        alpha_delta: float,
        alpha_L: float,
        ema_beta: float = 0.5,
        gamma: float = 1e-6,
        k_max: int = 5,
        deviation_signal: str = 's_1step',
    ) -> None:
        if not 0.0 < float(ema_beta) <= 1.0:
            raise ValueError(f'ema_beta must be in (0, 1], got {ema_beta}')
        if deviation_signal not in ('s_1step', 's_plan_raw'):
            raise ValueError(
                f"deviation_signal must be 's_1step' or 's_plan_raw', got {deviation_signal!r}"
            )
        self.epsilon_0 = float(epsilon_0)
        self.alpha_delta = float(alpha_delta)
        self.alpha_L = float(alpha_L)
        self.ema_beta = float(ema_beta)
        self.gamma = float(gamma)
        self.deviation_signal = str(deviation_signal)
        super().__init__(
            name=f'adarep_eps0_{self.epsilon_0:.4g}', k_max=k_max
        )
        self._d_bar: dict[int, float] = {}
        self._L_bar: dict[int, float] = {}
        self.last_eps: dict[int, float] = {}

    def reset_env(
        self, env_idx: int, episode_seed: int | None = None
    ) -> None:
        idx = int(env_idx)
        self._d_bar.pop(idx, None)
        self._L_bar.pop(idx, None)
        self.last_eps.pop(idx, None)

    def should_replan(
        self,
        env_idx: int,
        *,
        plan_age: int,
        step_idx: int,
        macro_step: int,
        signals: dict[str, float],
    ) -> bool:
        idx = int(env_idx)
        d_t = signals.get('s_1step', float('nan'))
        if d_t is not None and not math.isnan(float(d_t)):
            d_val = float(d_t)
            prev_d = self._d_bar.get(idx)
            self._d_bar[idx] = (
                d_val
                if prev_d is None
                else self.ema_beta * d_val + (1.0 - self.ema_beta) * prev_d
            )

        z_delta = signals.get('z_macro_delta', signals.get('z_step_delta', float('nan')))
        act_norm = signals.get('macro_action_norm', signals.get('action_norm', 0.0))
        if z_delta is not None and not math.isnan(float(z_delta)):
            a_val = 0.0 if (act_norm is None or math.isnan(float(act_norm))) else max(0.0, float(act_norm))
            L_hat = float(z_delta) / (a_val + self.gamma)
            prev_L = self._L_bar.get(idx)
            self._L_bar[idx] = (
                L_hat
                if prev_L is None
                else self.ema_beta * L_hat + (1.0 - self.ema_beta) * prev_L
            )

        d_bar = self._d_bar.get(idx, 0.0)
        L_bar = self._L_bar.get(idx, 0.0)
        eps_t = (
            self.epsilon_0
            * math.exp(-self.alpha_delta * d_bar)
            * math.exp(-self.alpha_L * L_bar)
        )
        self.last_eps[idx] = eps_t

        if int(plan_age) >= self.k_max:
            return True

        dev = signals.get(self.deviation_signal, float('nan'))
        if dev is None or math.isnan(float(dev)):
            return False
        return bool(float(dev) > eps_t)


def build_trigger(
    kind: str | None,
    param: Any = None,
    *,
    k_max: int = 5,
    **kwargs: Any,
) -> TriggerStrategy | None:
    """Factory building a Phase 4 ``TriggerStrategy`` from name & parameter."""
    if kind is None or str(kind).lower() in ('none', 'default', ''):
        return None
    key = str(kind).lower()
    if key in ('fixed_k', 'fixed'):
        k = int(param) if param is not None else int(kwargs.get('k', 5))
        return FixedIntervalTrigger(k=k, k_max=k_max)
    if key in ('random', 'random_matched'):
        p = float(param) if param is not None else float(kwargs.get('p', 0.5))
        return RandomMatchedTrigger(
            p=p,
            trigger_seed=int(kwargs.get('trigger_seed', 777)),
            k_max=k_max,
        )
    if key in ('planner_cost', 'planner'):
        thresh = float(param)
        metric = str(kwargs.get('metric', 'elite_std'))
        return PlannerCostTrigger(threshold=thresh, metric=metric, k_max=k_max)
    if key in ('fixed_surprise', 'surprise'):
        thresh = float(param)
        signal = str(kwargs.get('signal', 's_1step'))
        return FixedSurpriseTrigger(
            threshold=thresh,
            signal=signal,
            k_max=k_max,
            age_medians=kwargs.get('age_medians'),
        )
    if key == 'adarep':
        eps0 = float(param) if param is not None else float(kwargs['epsilon_0'])
        return AdaRePTrigger(
            epsilon_0=eps0,
            alpha_delta=float(kwargs.get('alpha_delta', 0.08)),
            alpha_L=float(kwargs.get('alpha_L', 0.01)),
            ema_beta=float(kwargs.get('ema_beta', 0.5)),
            gamma=float(kwargs.get('gamma', 1e-6)),
            k_max=k_max,
            deviation_signal=str(kwargs.get('deviation_signal', 's_1step')),
        )
    raise ValueError(f'Unknown trigger kind {kind!r}')
