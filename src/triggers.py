"""Pluggable macro-step replanning trigger strategies for Phase 4 (H3)."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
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


class MedianSubSurpriseTrigger(TriggerStrategy):
    """Strictly causal median-subtracted surprise trigger (Phase 5).

    Computes ``s_med_sub = s_t - median(s_{max(1, t-w):t-1})`` using only past
    macro-steps for the current episode. When fewer than 1 prior macro-step
    exists, falls back to ``0.0`` (no surprise spike) while still respecting
    ``k_max``.
    """

    def __init__(
        self,
        threshold: float,
        window: int = 3,
        signal: str = 's_1step',
        k_max: int = 5,
    ) -> None:
        if int(window) < 1:
            raise ValueError(f'window must be >= 1, got {window}')
        if signal not in ('s_1step', 's_plan_raw'):
            raise ValueError(
                f"signal must be 's_1step' or 's_plan_raw', got {signal!r}"
            )
        self.threshold = float(threshold)
        self.window = int(window)
        self.signal = str(signal)
        super().__init__(
            name=f'median_sub_w{self.window}_{self.threshold:.4g}',
            k_max=k_max,
        )
        self._history: dict[int, deque[float]] = {}
        self.last_score: dict[int, float] = {}

    def reset_env(
        self, env_idx: int, episode_seed: int | None = None
    ) -> None:
        idx = int(env_idx)
        self._history.pop(idx, None)
        self.last_score.pop(idx, None)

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
        hist = self._history.setdefault(idx, deque(maxlen=self.window))
        raw = signals.get(self.signal, float('nan'))
        raw_ok = raw is not None and not math.isnan(float(raw))

        if not raw_ok:
            score = float('nan')
            should_fire = False
        elif len(hist) < 1:
            score = 0.0
            should_fire = False
            hist.append(float(raw))
        else:
            baseline = float(np.median(np.asarray(hist, dtype=np.float64)))
            score = float(raw) - baseline
            should_fire = bool(score > self.threshold)
            hist.append(float(raw))

        self.last_score[idx] = score
        if int(plan_age) >= self.k_max:
            return True
        return should_fire


class GatedSurpriseTrigger(TriggerStrategy):
    """AND-gated surprise trigger verifying goal-progress or re-eval cost (Phase 5).

    Supports three causal ``gate_mode`` variants:
      - ``'goal_progress'``: ``(s_1step > surprise_threshold) & ((z_to_goal_dist - z_hat_to_goal_dist) > gate_threshold)``
      - ``'reeval_cost'``: ``(s_1step > surprise_threshold) & ((j_reeval - last_goal_cost) > gate_threshold)``
      - ``'median_sub_and_goal_progress'``: ``(s_med_sub > surprise_threshold) & ((z_to_goal_dist - z_hat_to_goal_dist) > gate_threshold)``
    """

    VALID_MODES = (
        'goal_progress',
        'reeval_cost',
        'median_sub_and_goal_progress',
    )

    def __init__(
        self,
        surprise_threshold: float,
        gate_threshold: float,
        gate_mode: str = 'goal_progress',
        window: int = 3,
        k_max: int = 5,
    ) -> None:
        if gate_mode not in self.VALID_MODES:
            raise ValueError(
                f'gate_mode must be one of {self.VALID_MODES}, got {gate_mode!r}'
            )
        if int(window) < 1:
            raise ValueError(f'window must be >= 1, got {window}')
        self.surprise_threshold = float(surprise_threshold)
        self.gate_threshold = float(gate_threshold)
        self.gate_mode = str(gate_mode)
        self.window = int(window)
        super().__init__(
            name=f'gated_{self.gate_mode}_{self.surprise_threshold:.4g}_{self.gate_threshold:.4g}',
            k_max=k_max,
        )
        self._history: dict[int, deque[float]] = {}
        self.last_surprise: dict[int, float] = {}
        self.last_gate: dict[int, float] = {}

    def reset_env(
        self, env_idx: int, episode_seed: int | None = None
    ) -> None:
        idx = int(env_idx)
        self._history.pop(idx, None)
        self.last_surprise.pop(idx, None)
        self.last_gate.pop(idx, None)

    def wants_reeval(self, plan_age: int, signals: dict[str, float]) -> bool:
        """Return True iff ``reeval_cost`` gate needs a 1-rollout ``predict_remaining_cost`` check."""
        if self.gate_mode != 'reeval_cost' or int(plan_age) >= self.k_max:
            return False
        s_val = signals.get('s_1step', float('nan'))
        if s_val is None or math.isnan(float(s_val)):
            return False
        return bool(float(s_val) > self.surprise_threshold)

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
        s_raw = signals.get('s_1step', float('nan'))
        s_ok = s_raw is not None and not math.isnan(float(s_raw))

        if self.gate_mode == 'median_sub_and_goal_progress':
            hist = self._history.setdefault(idx, deque(maxlen=self.window))
            if not s_ok:
                s_score = float('nan')
                has_baseline = False
            elif len(hist) < 1:
                s_score = 0.0
                has_baseline = False
                hist.append(float(s_raw))
            else:
                baseline = float(np.median(np.asarray(hist, dtype=np.float64)))
                s_score = float(s_raw) - baseline
                has_baseline = True
                hist.append(float(s_raw))
        else:
            s_score = float(s_raw) if s_ok else float('nan')
            has_baseline = True

        if self.gate_mode in ('goal_progress', 'median_sub_and_goal_progress'):
            z_g = signals.get('z_to_goal_dist', float('nan'))
            z_hat_g = signals.get('z_hat_to_goal_dist', float('nan'))
            if (
                z_g is not None
                and z_hat_g is not None
                and not math.isnan(float(z_g))
                and not math.isnan(float(z_hat_g))
            ):
                g_score = float(z_g) - float(z_hat_g)
            else:
                g_score = float('nan')
        else:  # 'reeval_cost'
            j_reeval = signals.get('j_reeval', float('nan'))
            j_prev = signals.get(
                'last_goal_cost', signals.get('goal_cost', float('nan'))
            )
            if (
                j_reeval is not None
                and j_prev is not None
                and not math.isnan(float(j_reeval))
                and not math.isnan(float(j_prev))
            ):
                g_score = float(j_reeval) - float(j_prev)
            else:
                g_score = float('nan')

        self.last_surprise[idx] = s_score
        self.last_gate[idx] = g_score

        if int(plan_age) >= self.k_max:
            return True
        if not has_baseline or math.isnan(s_score) or math.isnan(g_score):
            return False
        return bool(
            s_score > self.surprise_threshold and g_score > self.gate_threshold
        )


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
    if key in ('median_sub', 'median_sub_surprise'):
        thresh = float(
            param if param is not None else kwargs['threshold']
        )
        return MedianSubSurpriseTrigger(
            threshold=thresh,
            window=int(kwargs.get('window', 3)),
            signal=str(kwargs.get('signal', 's_1step')),
            k_max=k_max,
        )
    if key in ('gated_surprise', 'gated', 'and_gate'):
        if isinstance(param, dict):
            s_thr = float(param['surprise_threshold'])
            g_thr = float(param['gate_threshold'])
        elif isinstance(param, (list, tuple)):
            s_thr = float(param[0])
            g_thr = float(param[1])
        else:
            s_thr = float(
                kwargs.get('surprise_threshold', param)
            )
            g_thr = float(kwargs['gate_threshold'])
        return GatedSurpriseTrigger(
            surprise_threshold=s_thr,
            gate_threshold=g_thr,
            gate_mode=str(kwargs.get('gate_mode', 'goal_progress')),
            window=int(kwargs.get('window', 3)),
            k_max=k_max,
        )
    raise ValueError(f'Unknown trigger kind {kind!r}')
