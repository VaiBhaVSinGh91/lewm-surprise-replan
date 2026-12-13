"""Deterministic visual distractors and physical shocks (Phases 3 & 4).

All distractors and physical shocks are pure functions of ``(episode_seed, step_idx)``
so results are bit-for-bit identical across batch sizes (``num_envs=1`` vs ``4``) and
GPU shards.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from typing import Any

import cv2
import numpy as np


PUSHT_DEFAULT_VARIATIONS: tuple[str, ...] = (
    'agent.start_position',
    'block.start_position',
    'block.angle',
)

CLASS_A_HUE_DEGREES: dict[str, float] = {
    'mild': 10.0,
    'moderate': 20.0,
    'severe': 30.0,
}

CLASS_B_PATCH_FRACS: dict[str, float] = {
    'mild': 0.10,
    'moderate': 0.18,
    'severe': 0.28,
}

CLASS_C_SHOCK_CONFIGS: dict[str, dict[str, Any]] = {
    'mild': {
        'shock_type': 'block_nudge',
        'magnitude_px': 25.0,
        'angle_rad': 0.25,
        'action_kick': 0.45,
        'start_step': 10,
        'end_step': 15,
    },
    'moderate': {
        'shock_type': 'block_nudge',
        'magnitude_px': 35.0,
        'angle_rad': 0.35,
        'action_kick': 0.65,
        'start_step': 10,
        'end_step': 15,
    },
    'severe': {
        'shock_type': 'block_nudge',
        'magnitude_px': 55.0,
        'angle_rad': 0.45,
        'action_kick': 0.85,
        'start_step': 10,
        'end_step': 15,
    },
}

OPTTA_DARK_FACTORS: dict[str, float] = {
    'mild': 0.95,
    'moderate': 0.90,
    'severe': 0.85,
}

OPTTA_CONTRAST_FACTORS: dict[str, float] = {
    'mild': 0.75,
    'moderate': 1.25,
    'severe': 0.50,
}

OPTTA_BLUR_SIGMAS: dict[str, float] = {
    'mild': 2.0,
    'moderate': 4.0,
    'severe': 6.0,
}

OPTTA_SNP_DENSITIES: dict[str, float] = {
    'mild': 0.025,
    'moderate': 0.050,
    'severe': 0.075,
}

OPTTA_SHIFT_PIXELS: dict[str, int] = {
    'mild': 10,
    'moderate': 20,
    'severe': 30,
}


def optta_hue(frame: np.ndarray, degrees: float) -> np.ndarray:
    """OpTTA RGB->HSV hue rotation by ``degrees`` (H = (H + round(deg/2)) % 180)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    shift = int(round(float(degrees) / 2.0))
    hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + shift) % 180).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def optta_dark(frame: np.ndarray, factor: float) -> np.ndarray:
    """OpTTA multiplicative darkening ``clip(frame * factor, 0, 255)``."""
    return np.clip(frame.astype(np.float32) * float(factor), 0.0, 255.0).astype(
        np.uint8
    )


def optta_contrast(frame: np.ndarray, factor: float) -> np.ndarray:
    """OpTTA contrast scaling ``clip(128 + factor * (frame - 128), 0, 255)``."""
    return np.clip(
        128.0 + float(factor) * (frame.astype(np.float32) - 128.0), 0.0, 255.0
    ).astype(np.uint8)


def optta_gamma(frame: np.ndarray, gamma: float) -> np.ndarray:
    """OpTTA gamma transform ``clip(255 * (frame / 255)^gamma, 0, 255)``."""
    return np.clip(
        255.0 * (frame.astype(np.float32) / 255.0) ** float(gamma), 0.0, 255.0
    ).astype(np.uint8)


def optta_blur(frame: np.ndarray, sigma: float) -> np.ndarray:
    """OpTTA Gaussian blur with ``k = max(3, int(2*round(3*sigma)+1))``."""
    sig = float(sigma)
    k = max(3, int(2 * round(3.0 * sig) + 1))
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(frame, (k, k), sigmaX=sig, sigmaY=sig)


def optta_snp(frame: np.ndarray, density: float, seed: int) -> np.ndarray:
    """OpTTA deterministic salt-and-pepper noise at ``density``."""
    h, w = frame.shape[:2]
    n = int(float(density) * h * w)
    out = frame.copy()
    if n <= 0:
        return out
    rng = np.random.RandomState(int(seed) & 0xFFFFFFFF)
    ys_w = rng.randint(0, h, size=n)
    xs_w = rng.randint(0, w, size=n)
    out[ys_w, xs_w] = 255
    ys_b = rng.randint(0, h, size=n)
    xs_b = rng.randint(0, w, size=n)
    out[ys_b, xs_b] = 0
    return out


def optta_shift(frame: np.ndarray, px: int) -> np.ndarray:
    """OpTTA image translation right & down by ``px`` with border replication."""
    h, w = frame.shape[:2]
    mat = np.array(
        [[1.0, 0.0, float(px)], [0.0, 1.0, float(px)]], dtype=np.float32
    )
    return cv2.warpAffine(frame, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)


def build_fov_bg_options(
    extra_variations: Iterable[str] | None = None,
    variation_values: dict[str, Any] | None = None,
    include_pusht_defaults: bool = True,
) -> dict[str, Any]:
    """Build ``World.reset(..., options=...)`` preserving PushT default variations."""
    opts: dict[str, Any] = {}
    if extra_variations is not None:
        keys = list(PUSHT_DEFAULT_VARIATIONS) if include_pusht_defaults else []
        for k in extra_variations:
            if k not in keys:
                keys.append(k)
        opts['variation'] = keys
    elif variation_values is None and include_pusht_defaults:
        opts['variation'] = list(PUSHT_DEFAULT_VARIATIONS) + ['background.color']

    if variation_values is not None:
        opts['variation_values'] = dict(variation_values)
    return opts


def _reflect_1d(pos: float, bound: float) -> int:
    if bound <= 0:
        return 0
    period = 2.0 * bound
    m = pos % period
    return int(round(period - m if m > bound else m))


class VisualDistractor(ABC):
    """Base interface for deterministic Phase 3 & 4 visual/physical perturbations."""

    name: str
    severity: str
    apply_to_goal: bool

    @abstractmethod
    def is_active(self, step_idx: int) -> bool:
        """Return True if the perturbation is active on ``step_idx``."""

    @abstractmethod
    def transform_frame(
        self, frame: np.ndarray, episode_seed: int, step_idx: int
    ) -> np.ndarray:
        """Transform a single ``(H, W, 3)`` ``uint8`` RGB frame."""

    def transform_goal(
        self, goal: np.ndarray, episode_seed: int
    ) -> np.ndarray:
        """Transform a ``(H, W, 3)`` ``uint8`` goal frame if ``apply_to_goal``."""
        if not self.apply_to_goal:
            return goal.copy()
        return self.transform_frame(goal, episode_seed=episode_seed, step_idx=0)


class ClassAHueDistractor(VisualDistractor):
    """Class A static visual distractor: OpTTA hue shift on both pixels and goal."""

    def __init__(self, severity: str = 'moderate') -> None:
        if severity not in CLASS_A_HUE_DEGREES:
            raise ValueError(
                f'Unknown severity {severity!r}; expected {sorted(CLASS_A_HUE_DEGREES)}'
            )
        self.name = 'class_a'
        self.severity = severity
        self.degrees = CLASS_A_HUE_DEGREES[severity]
        self.apply_to_goal = True

    def is_active(self, step_idx: int) -> bool:
        return True

    def transform_frame(
        self, frame: np.ndarray, episode_seed: int, step_idx: int
    ) -> np.ndarray:
        return optta_hue(frame, self.degrees)


class OpTTAStaticDistractor(VisualDistractor):
    """Additional deterministic OpTTA static visual corruptions (pixels & goal)."""

    def __init__(self, kind: str, severity: str = 'moderate') -> None:
        self.kind = kind.lower()
        self.name = f'optta_{self.kind}'
        self.severity = severity
        self.apply_to_goal = True
        valid = {'hue', 'dark', 'contrast', 'blur', 'snp', 'shift'}
        if self.kind not in valid:
            raise ValueError(f'Unknown OpTTA kind {kind!r}; expected {sorted(valid)}')
        if severity not in ('mild', 'moderate', 'severe'):
            raise ValueError(f'Unknown severity {severity!r}')

    def is_active(self, step_idx: int) -> bool:
        return True

    def transform_frame(
        self, frame: np.ndarray, episode_seed: int, step_idx: int
    ) -> np.ndarray:
        if self.kind == 'hue':
            return optta_hue(frame, CLASS_A_HUE_DEGREES[self.severity])
        if self.kind == 'dark':
            return optta_dark(frame, OPTTA_DARK_FACTORS[self.severity])
        if self.kind == 'contrast':
            return optta_contrast(frame, OPTTA_CONTRAST_FACTORS[self.severity])
        if self.kind == 'blur':
            return optta_blur(frame, OPTTA_BLUR_SIGMAS[self.severity])
        if self.kind == 'snp':
            return optta_snp(
                frame,
                OPTTA_SNP_DENSITIES[self.severity],
                seed=(int(episode_seed) * 1009 + 14 + int(step_idx)),
            )
        return optta_shift(frame, OPTTA_SHIFT_PIXELS[self.severity])

    def transform_goal(
        self, goal: np.ndarray, episode_seed: int
    ) -> np.ndarray:
        if self.kind == 'snp':
            return optta_snp(
                goal,
                OPTTA_SNP_DENSITIES[self.severity],
                seed=(int(episode_seed) * 1009 + 7),
            )
        return self.transform_frame(goal, episode_seed=episode_seed, step_idx=0)


class ClassBMovingPatchDistractor(VisualDistractor):
    """Class B transient visual shock: deterministic checkerboard patch on steps 10..24."""

    def __init__(
        self,
        severity: str = 'moderate',
        start_step: int = 10,
        end_step: int = 25,
    ) -> None:
        if severity not in CLASS_B_PATCH_FRACS:
            raise ValueError(
                f'Unknown severity {severity!r}; expected {sorted(CLASS_B_PATCH_FRACS)}'
            )
        self.name = 'class_b'
        self.severity = severity
        self.patch_frac = CLASS_B_PATCH_FRACS[severity]
        self.start_step = int(start_step)
        self.end_step = int(end_step)
        self.apply_to_goal = False

    def is_active(self, step_idx: int) -> bool:
        return self.start_step <= int(step_idx) < self.end_step

    def _patch_box_and_tile(
        self, h: int, w: int, episode_seed: int, step_idx: int
    ) -> tuple[int, int, int, int, np.ndarray]:
        ph = max(4, int(round(self.patch_frac * h)))
        pw = max(4, int(round(self.patch_frac * w)))
        rng = np.random.default_rng((int(episode_seed) * 7919 + 17) & 0xFFFFFFFF)
        y0 = float(rng.uniform(0.0, max(1.0, float(h - ph))))
        x0 = float(rng.uniform(0.0, max(1.0, float(w - pw))))
        angle = float(rng.uniform(0.0, 2.0 * math.pi))
        speed = float(rng.uniform(8.0, 14.0))

        dt = int(step_idx) - self.start_step
        y = _reflect_1d(y0 + speed * math.sin(angle) * dt, float(h - ph))
        x = _reflect_1d(x0 + speed * math.cos(angle) * dt, float(w - pw))

        cell = max(4, min(ph, pw) // 4)
        yy = np.arange(ph)[:, None] // cell
        xx = np.arange(pw)[None, :] // cell
        parity = ((yy + xx) % 2) == 0
        tile = np.where(parity[..., None], np.uint8(255), np.uint8(15))
        tile = np.broadcast_to(tile, (ph, pw, 3)).copy()
        return y, x, ph, pw, tile

    def transform_frame(
        self, frame: np.ndarray, episode_seed: int, step_idx: int
    ) -> np.ndarray:
        if not self.is_active(step_idx):
            return frame
        h, w = frame.shape[:2]
        y, x, ph, pw, tile = self._patch_box_and_tile(h, w, episode_seed, step_idx)
        out = frame.copy()
        out[y : y + ph, x : x + pw] = tile
        return out


class ClassCPhysicalShock(VisualDistractor):
    """Class C physical shock: deterministic mid-episode block nudge or action kick.

    Pure function of ``(episode_seed, step_idx)``:
      - ``shock_type='block_nudge'``: displaces PushT block (or Reacher qpos) once at
        ``step_idx == start_step`` and marks ``perturbation_active`` during
        ``start_step <= step_idx < end_step`` (or ``step_idx == start_step``).
      - ``shock_type='action_kick'``: adds a deterministic impulse to the agent
        action during ``start_step <= step_idx < end_step`` (1 macro-step).
    """

    def __init__(
        self,
        severity: str = 'moderate',
        shock_type: str | None = None,
        start_step: int | None = None,
        end_step: int | None = None,
        magnitude_px: float | None = None,
        angle_rad: float | None = None,
        action_kick: float | None = None,
    ) -> None:
        if severity not in CLASS_C_SHOCK_CONFIGS:
            raise ValueError(
                f'Unknown severity {severity!r}; expected {sorted(CLASS_C_SHOCK_CONFIGS)}'
            )
        cfg = CLASS_C_SHOCK_CONFIGS[severity]
        self.name = 'class_c'
        self.severity = severity
        self.shock_type = str(shock_type or cfg['shock_type'])
        if self.shock_type not in ('block_nudge', 'action_kick'):
            raise ValueError(
                f"shock_type must be 'block_nudge' or 'action_kick', got {self.shock_type!r}"
            )
        self.start_step = int(cfg['start_step'] if start_step is None else start_step)
        self.end_step = int(cfg['end_step'] if end_step is None else end_step)
        self.magnitude_px = float(
            cfg['magnitude_px'] if magnitude_px is None else magnitude_px
        )
        self.angle_rad = float(cfg['angle_rad'] if angle_rad is None else angle_rad)
        self.action_kick = float(
            cfg['action_kick'] if action_kick is None else action_kick
        )
        self.apply_to_goal = False

    def is_active(self, step_idx: int) -> bool:
        t = int(step_idx)
        if self.shock_type == 'block_nudge':
            return t == self.start_step
        return self.start_step <= t < self.end_step

    def transform_frame(
        self, frame: np.ndarray, episode_seed: int, step_idx: int
    ) -> np.ndarray:
        return frame

    def apply_physical_state(
        self,
        world: Any,
        step_idx: int,
        episode_seeds: Sequence[int],
        alive_mask: Sequence[bool] | None = None,
    ) -> np.ndarray:
        """Apply deterministic physical state shock to ``world`` prior to observation."""
        n_envs = len(episode_seeds)
        active = np.zeros(n_envs, dtype=bool)
        if self.shock_type != 'block_nudge' or int(step_idx) != self.start_step:
            return active

        h, w = world.infos['pixels'].shape[2:4]
        for i, ep_seed in enumerate(episode_seeds):
            if alive_mask is not None and not alive_mask[i]:
                continue
            raw = world.envs.envs[i].unwrapped
            rng = np.random.default_rng((int(ep_seed) * 997 + 13) & 0xFFFFFFFF)
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            sign = float(rng.choice([-1.0, 1.0]))

            if hasattr(raw, 'block') and hasattr(raw, 'space'):
                dx = self.magnitude_px * math.cos(ang)
                dy = self.magnitude_px * math.sin(ang)
                bx = float(np.clip(raw.block.position.x + dx, 70.0, 442.0))
                by = float(np.clip(raw.block.position.y + dy, 70.0, 442.0))
                raw.block.position = (bx, by)
                raw.block.angle = float(raw.block.angle + sign * self.angle_rad)
                raw.space.step(raw.dt)
                img = raw.render()
                if img.shape[:2] != (h, w):
                    from PIL import Image

                    img = np.array(
                        Image.fromarray(img).resize((w, h), Image.BILINEAR)
                    )
                world.infos['pixels'][i, 0] = img
                cur_obs = raw._get_obs()
                if 'state' in world.infos:
                    world.infos['state'][i, 0] = cur_obs
                if 'proprio' in world.infos:
                    world.infos['proprio'][i, 0] = np.concatenate(
                        (cur_obs[:2], cur_obs[-2:])
                    )
                active[i] = True
            elif hasattr(raw, 'set_state') and hasattr(raw, 'env'):
                qpos = np.copy(raw.env.physics.data.qpos)
                qvel = np.copy(raw.env.physics.data.qvel)
                qpos = qpos + np.array([math.cos(ang), math.sin(ang)]) * self.angle_rad
                raw.set_state(qpos, qvel)
                world.infos['pixels'][i, 0] = raw.render(width=w, height=h)
                if 'qpos' in world.infos:
                    world.infos['qpos'][i, 0] = qpos
                active[i] = True
        return active

    def perturb_action(
        self,
        actions: np.ndarray,
        step_idx: int,
        episode_seeds: Sequence[int],
        alive_mask: Sequence[bool] | None = None,
    ) -> np.ndarray:
        """Apply deterministic action impulse when ``shock_type == 'action_kick'``."""
        if self.shock_type != 'action_kick' or not (
            self.start_step <= int(step_idx) < self.end_step
        ):
            return actions
        out = actions.copy()
        for i, ep_seed in enumerate(episode_seeds):
            if alive_mask is not None and not alive_mask[i]:
                continue
            if np.isnan(out[i]).any():
                continue
            rng = np.random.default_rng((int(ep_seed) * 997 + 71) & 0xFFFFFFFF)
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            kick = np.array(
                [self.action_kick * math.cos(ang), self.action_kick * math.sin(ang)],
                dtype=out.dtype,
            )
            if kick.shape != out[i].shape:
                kick = np.resize(kick, out[i].shape).astype(out.dtype)
            out[i] = np.clip(out[i] + kick, -1.0, 1.0)
        return out


class ClassDCombinedDistractor(VisualDistractor):
    """Class D combined perturbation: Class C physical shock + Class B visual patch."""

    def __init__(
        self,
        severity: str = 'moderate',
        visual_severity: str = 'moderate',
        shock_type: str | None = None,
        start_step: int | None = None,
        end_step: int | None = None,
        magnitude_px: float | None = None,
        angle_rad: float | None = None,
        action_kick: float | None = None,
    ) -> None:
        self.name = 'class_d'
        self.severity = severity
        self.physical_shock = ClassCPhysicalShock(
            severity=severity,
            shock_type=shock_type,
            start_step=start_step,
            end_step=end_step,
            magnitude_px=magnitude_px,
            angle_rad=angle_rad,
            action_kick=action_kick,
        )
        self.visual_distractor = ClassBMovingPatchDistractor(
            severity=visual_severity, start_step=10, end_step=25
        )
        self.apply_to_goal = False

    def is_active(self, step_idx: int) -> bool:
        return self.physical_shock.is_active(
            step_idx
        ) or self.visual_distractor.is_active(step_idx)

    def transform_frame(
        self, frame: np.ndarray, episode_seed: int, step_idx: int
    ) -> np.ndarray:
        return self.visual_distractor.transform_frame(
            frame, episode_seed=episode_seed, step_idx=step_idx
        )

    def apply_physical_state(
        self,
        world: Any,
        step_idx: int,
        episode_seeds: Sequence[int],
        alive_mask: Sequence[bool] | None = None,
    ) -> np.ndarray:
        return self.physical_shock.apply_physical_state(
            world, step_idx, episode_seeds, alive_mask=alive_mask
        )

    def perturb_action(
        self,
        actions: np.ndarray,
        step_idx: int,
        episode_seeds: Sequence[int],
        alive_mask: Sequence[bool] | None = None,
    ) -> np.ndarray:
        return self.physical_shock.perturb_action(
            actions, step_idx, episode_seeds, alive_mask=alive_mask
        )


def build_distractor(
    name: str | None, severity: str = 'moderate', **kwargs: Any
) -> VisualDistractor | None:
    """Factory returning a Phase 3/4 ``VisualDistractor`` or ``None`` for clean."""
    if name is None or str(name).lower() in ('none', 'clean', ''):
        return None
    key = str(name).lower()
    if ':' in key:
        key, severity = key.split(':', 1)
    if key in ('class_a', 'static_hue'):
        return ClassAHueDistractor(severity=severity)
    if key in ('class_b', 'transient_moving_patch', 'moving_patch'):
        return ClassBMovingPatchDistractor(severity=severity)
    if key in ('class_c', 'physical_shock'):
        return ClassCPhysicalShock(severity=severity, **kwargs)
    if key in ('class_d', 'combined', 'combined_shock'):
        return ClassDCombinedDistractor(severity=severity, **kwargs)
    if key.startswith('optta_'):
        return OpTTAStaticDistractor(kind=key[len('optta_') :], severity=severity)
    if key in ('hue', 'dark', 'contrast', 'blur', 'snp', 'shift'):
        return OpTTAStaticDistractor(kind=key, severity=severity)
    raise ValueError(f'Unknown distractor {name!r}')


def apply_physical_perturbation(
    world: Any,
    perturbation: VisualDistractor | None,
    step_idx: int,
    episode_seeds: Sequence[int],
    alive_mask: Sequence[bool] | None = None,
) -> np.ndarray:
    """Apply physical state shock (if ``perturbation`` supports it) to ``world``."""
    n_envs = len(episode_seeds)
    if perturbation is None or not hasattr(perturbation, 'apply_physical_state'):
        return np.zeros(n_envs, dtype=bool)
    return perturbation.apply_physical_state(
        world, step_idx, episode_seeds, alive_mask=alive_mask
    )


def _apply_to_image_array(
    arr: np.ndarray,
    fn,
    episode_seeds: Sequence[int],
    step_indices: Sequence[int],
    mask: Sequence[bool] | None = None,
) -> np.ndarray:
    """Apply ``fn(frame_hwc, seed, step)`` across ``(N, T, H, W, C)`` or ``(N, H, W, C)``."""
    out = arr.copy()
    if out.ndim == 5:
        n, t = out.shape[:2]
        for i in range(n):
            if mask is not None and not mask[i]:
                continue
            s_i = int(episode_seeds[i])
            st_i = int(step_indices[i])
            for k in range(t):
                out[i, k] = fn(out[i, k], s_i, st_i)
    elif out.ndim == 4:
        n = out.shape[0]
        for i in range(n):
            if mask is not None and not mask[i]:
                continue
            out[i] = fn(out[i], int(episode_seeds[i]), int(step_indices[i]))
    else:
        raise ValueError(f'Expected 4D or 5D image array, got shape {out.shape}')
    return out


def apply_distractor_to_infos(
    infos: dict[str, Any],
    distractor: VisualDistractor | None,
    episode_seeds: Sequence[int],
    step_indices: Sequence[int],
    apply_to_goal: bool | None = None,
) -> np.ndarray:
    """Apply ``distractor`` deterministically to ``infos`` without mutating inputs.

    Returns:
        Boolean ``perturbation_active`` mask of shape ``(N,)``.
    """
    n_envs = len(episode_seeds)
    if len(step_indices) != n_envs:
        raise ValueError(
            f'episode_seeds len ({n_envs}) != step_indices len ({len(step_indices)})'
        )
    if distractor is None:
        return np.zeros(n_envs, dtype=bool)

    active_mask = np.array(
        [bool(distractor.is_active(int(st))) for st in step_indices], dtype=bool
    )
    if 'pixels' in infos and isinstance(infos['pixels'], np.ndarray):
        infos['pixels'] = _apply_to_image_array(
            infos['pixels'],
            distractor.transform_frame,
            episode_seeds,
            step_indices,
            mask=active_mask,
        )

    should_goal = (
        distractor.apply_to_goal if apply_to_goal is None else bool(apply_to_goal)
    )
    if should_goal and 'goal' in infos and isinstance(infos['goal'], np.ndarray):
        infos['goal'] = _apply_to_image_array(
            infos['goal'],
            lambda g, seed, _st: distractor.transform_goal(g, episode_seed=seed),
            episode_seeds,
            step_indices,
            mask=None,
        )

    infos['perturbation_active'] = active_mask.copy()
    return active_mask
