# Copyright (c) Microsoft. All rights reserved.

"""Future-KL Influenced Policy Optimization (arXiv:2603.19835), independent of VERL."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from numbers import Real
from typing import Any, Literal

import torch
from torch.nn.functional import pad

FIPO_PER_ROLLOUT_MEAN_LOSS_MODE = "fipo_per_rollout_mean"
FIPO_CONFIG_ENV_VAR = "AGL_FIPO_CONFIG"
KLEstimator = Literal["k1", "k2", "k3"]


def _finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _positive(name: str, value: float) -> None:
    if _finite(name, value) <= 0:
        raise ValueError(f"{name} must be positive")


def _validate_scan(decay_rate: float, gamma: float | None, chunk_size: int) -> None:
    _positive("decay_rate", decay_rate)
    if gamma is not None and not 0 <= _finite("gamma", gamma) <= 1:
        raise ValueError("gamma must be in [0, 1]")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")


def _validate_estimator(estimator: str) -> None:
    if estimator not in ("k1", "k2", "k3"):
        raise ValueError("kl_estimator must be k1, k2 or k3")


def validate_clip_ratio_c(clip_ratio_c: float) -> float:
    value = _finite("clip_ratio_c", clip_ratio_c)
    if value <= 1:
        raise ValueError("clip_ratio_c must be greater than 1.0")
    return value


def _get(config: Any, name: str) -> Any:
    return config.get(name) if isinstance(config, Mapping) else getattr(config, name, None)


@dataclass(frozen=True)
class FIPOConfig:
    """Influence, safety and PPO controls shared by the driver and actor workers."""

    decay_rate: float = 32.0
    gamma: float | None = None
    future_kl_coef: float = 1.0
    clip_range: float | None = 0.2
    clip_high_only: bool = True
    clip_low: float | None = None
    clip_high: float | None = None
    safety_threshold: float | None = 2.0
    safety_min_weight: float = 0.8
    dual_clip_participation_mask: bool = True
    use_dual_clip: bool = True
    max_future_kl: float = 20.0
    chunk_size: int = 128
    kl_estimator: KLEstimator = "k1"

    def __post_init__(self) -> None:
        _validate_scan(self.decay_rate, self.gamma, self.chunk_size)
        _validate_estimator(self.kl_estimator)
        for name in ("clip_high_only", "dual_clip_participation_mask", "use_dual_clip"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        for name in ("future_kl_coef", "clip_range", "clip_low", "clip_high"):
            value = getattr(self, name)
            if value is None and name != "future_kl_coef":
                continue
            if _finite(name, value) < 0:
                raise ValueError(f"{name} must be non-negative")
        _positive("max_future_kl", self.max_future_kl)
        if self.safety_threshold is not None:
            _positive("safety_threshold", self.safety_threshold)
        if not 0 <= _finite("safety_min_weight", self.safety_min_weight) <= 1:
            raise ValueError("safety_min_weight must be in [0, 1]")
        lower, upper = self.resolved_clip_bounds()
        if lower is not None and upper is not None and lower > upper:
            raise ValueError("resolved clip_low must not exceed clip_high")

    @property
    def effective_gamma(self) -> float:
        return self.gamma if self.gamma is not None else 2.0 ** (-1.0 / self.decay_rate)

    def resolved_clip_bounds(self) -> tuple[float | None, float | None]:
        lower, upper = self.clip_low, self.clip_high
        if self.clip_range is None and lower is None and upper is None:
            return None, None
        if lower is None:
            lower = 1.0 if self.clip_high_only else 0.0
            if not self.clip_high_only and self.clip_range is not None:
                lower = max(0.0, 1.0 - self.clip_range)
        if upper is None and self.clip_range is not None:
            upper = 1.0 + self.clip_range
        return lower, upper

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), allow_nan=False)

    @classmethod
    def from_json(cls, raw: str) -> FIPOConfig:
        return cls.from_mapping(json.loads(raw))

    @classmethod
    def from_mapping(cls, raw: Any) -> FIPOConfig:
        if raw is None:
            return cls()
        if isinstance(raw, cls):
            return raw
        if not isinstance(raw, Mapping) and not callable(getattr(raw, "items", None)):
            raise ValueError("FIPO config must be a mapping")
        values = dict(raw.items())
        values.pop("_target_", None)
        unknown = values.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown FIPO config keys: {', '.join(sorted(map(str, unknown)))}")
        return cls(**values)

    @classmethod
    def from_actor_config(cls, config: Any) -> FIPOConfig:
        for source in (_get(config, "policy_loss"), config):
            raw = _get(source, "fipo")
            if raw is not None:
                return cls.from_mapping(raw)
        env = os.environ.get(FIPO_CONFIG_ENV_VAR)
        return cls.from_json(env) if env and env.strip() else cls()

    @classmethod
    def from_hydra_config(cls, config: Any) -> FIPOConfig:
        actor = _get(_get(config, "actor_rollout_ref"), "actor")
        for source in (_get(actor, "policy_loss"), actor, _get(config, "agentlightning")):
            raw = _get(source, "fipo")
            if raw is not None:
                return cls.from_mapping(raw)
        return cls()


def _check_shapes(reference: torch.Tensor, *others: torch.Tensor) -> None:
    if reference.ndim != 2 or any(t.shape != reference.shape for t in others):
        raise ValueError("expected matching 2D tensors of shape (batch, length)")


def _compute_dtype(tensor: torch.Tensor) -> torch.dtype:
    return torch.float64 if tensor.dtype == torch.float64 else torch.float32


def compute_per_token_kl(
    log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    *,
    kl_estimator: KLEstimator = "k1",
    max_abs_log_ratio: float = 20.0,
) -> torch.Tensor:
    """Return signed log ratios (k1) or the optional k2/k3 estimates."""
    _check_shapes(log_prob, old_log_prob)
    _validate_estimator(kl_estimator)
    _positive("max_abs_log_ratio", max_abs_log_ratio)
    dtype = _compute_dtype(log_prob)
    with torch.autocast(device_type=log_prob.device.type, enabled=False):
        delta = (log_prob.to(dtype) - old_log_prob.to(dtype)).clamp(-max_abs_log_ratio, max_abs_log_ratio)
        if kl_estimator == "k2":
            return 0.5 * delta.square()
        if kl_estimator == "k3":
            return torch.expm1(-delta) + delta
        return delta


def _log_discount(decay_rate: float, gamma: float | None, dtype: torch.dtype) -> float:
    if gamma == 0:
        return -torch.finfo(dtype).max
    log_gamma = -math.log(2.0) / decay_rate if gamma is None else math.log(gamma)
    return max(log_gamma, -torch.finfo(dtype).max)


def _reverse_scan(values: torch.Tensor, log_gamma: float) -> torch.Tensor:
    """Scan parallel pairs in linear work. Each level halves the sequence length.

    Even positions satisfy F[2i] = (x[2i] + gamma*x[2i+1]) + gamma**2*F[2i+2].
    Once those are known, each odd position needs just its right neighbor.
    """
    length = values.size(-1)
    if length == 1:
        return values
    if length % 2:
        values = pad(values, (0, 1))
    even, odd = values[..., ::2], values[..., 1::2]
    discount = math.exp(log_gamma)
    even_future = _reverse_scan(even + discount * odd, 2 * log_gamma)
    odd_future = odd + discount * pad(even_future[..., 1:], (0, 1))
    return torch.stack((even_future, odd_future), dim=-1).flatten(-2)[..., :length]


def compute_discounted_future_kl(
    log_ratio: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    decay_rate: float = 32.0,
    gamma: float | None = None,
    participation_mask: torch.Tensor | None = None,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Inclusive discounted suffix sums. Masked positions still consume time."""
    _check_shapes(log_ratio, response_mask)
    if participation_mask is not None:
        _check_shapes(log_ratio, participation_mask)
    _validate_scan(decay_rate, gamma, chunk_size)
    dtype = _compute_dtype(log_ratio)
    with torch.autocast(device_type=log_ratio.device.type, enabled=False):
        if not log_ratio.numel():
            return torch.empty_like(log_ratio, dtype=dtype)
        active = response_mask > 0
        contributing = active if participation_mask is None else active & (participation_mask > 0)
        delta = torch.where(contributing, log_ratio.to(dtype), 0.0)
        log_gamma = _log_discount(decay_rate, gamma, dtype)
        # An underflowed discount leaves only the diagonal, even for subnormal half-lives.
        if math.exp(log_gamma) == 0:
            return delta

        # Scan each block locally, then scan block totals to obtain the incoming
        # carry at each boundary. No inverse discounts or quadratic matrices.
        length = delta.size(1)
        width = min(chunk_size, length)
        if length % width:
            delta = pad(delta, (0, -length % width))
        blocks = delta.unflatten(1, (-1, width))
        local = _reverse_scan(blocks, log_gamma)
        if width < length:
            totals = _reverse_scan(local[..., 0], width * log_gamma)
            carry = pad(totals[:, 1:], (0, 1))
            distances = torch.arange(width, 0, -1, device=delta.device, dtype=dtype)
            local = local + carry.unsqueeze(-1) * torch.exp(log_gamma * distances)
        return torch.where(active, local.flatten(1)[:, :length], 0.0)


def compute_rollout_discounted_future_kl(
    log_ratio: torch.Tensor,
    response_mask: torch.Tensor,
    rollout_ids: Any,
    *,
    decay_rate: float = 32.0,
    gamma: float | None = None,
    participation_mask: torch.Tensor | None = None,
    chunk_size: int = 128,
    turn_gap: int = 1,
) -> torch.Tensor:
    """Carry Future-KL across chronological rows, skipping empty turns and edge padding."""
    _check_shapes(log_ratio, response_mask)
    ids = rollout_ids.tolist() if hasattr(rollout_ids, "tolist") else list(rollout_ids)
    if len(ids) != log_ratio.size(0):
        raise ValueError("rollout_ids length must match the number of rows")
    if isinstance(turn_gap, bool) or not isinstance(turn_gap, int) or turn_gap < 0:
        raise ValueError("turn_gap must be a non-negative integer")
    local = compute_discounted_future_kl(
        log_ratio,
        response_mask,
        decay_rate=decay_rate,
        gamma=gamma,
        participation_mask=participation_mask,
        chunk_size=chunk_size,
    )
    if not local.numel() or len(set(ids)) == len(ids):
        return local

    with torch.autocast(device_type=local.device.type, enabled=False):
        active = response_mask > 0
        positions = torch.arange(local.size(1), device=local.device)
        first = active.int().argmax(dim=1)
        last = torch.where(active, positions, -1).amax(dim=1)
        distances = (last[:, None] - positions).clamp_min(0).to(local.dtype) + turn_gap
        log_gamma = _log_discount(decay_rate, gamma, local.dtype)
        discounts = torch.exp(log_gamma * distances)
        # Only the first active token of each turn is needed for earlier turns.
        starts = local.gather(1, first[:, None]).squeeze(1)
        factors = discounts.gather(1, first[:, None]).squeeze(1)
        factors = torch.where(last < 0, 1.0, factors)
        zero = local.new_zeros(())
        carries: dict[Any, torch.Tensor] = {}
        incoming = [zero] * len(ids)
        for row in reversed(range(len(ids))):
            key = ids[row]
            incoming[row] = carries.get(key, zero)
            carries[key] = starts[row] + factors[row] * incoming[row]
        return torch.where(active, local + discounts * torch.stack(incoming)[:, None], 0.0)


@torch.no_grad()
def compute_fipo_influence(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    config: FIPOConfig | None = None,
    *,
    clip_ratio_c: float | None = 3.0,
    rollout_ids: Any = None,
    turn_gap: int = 1,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute detached influence weights and per-token diagnostics."""
    _check_shapes(log_prob, old_log_prob, advantages, response_mask)
    cfg = config or FIPOConfig()
    if cfg.dual_clip_participation_mask and clip_ratio_c is not None:
        clip_ratio_c = validate_clip_ratio_c(clip_ratio_c)
    dtype = _compute_dtype(log_prob)
    out_dtype = log_prob.dtype if log_prob.is_floating_point() else torch.float32
    with torch.autocast(device_type=log_prob.device.type, enabled=False):
        active = response_mask > 0
        safe_log = torch.where(active, log_prob.to(dtype), 0.0)
        safe_old = torch.where(active, old_log_prob.to(dtype), 0.0)
        safe_adv = torch.where(active, advantages.to(dtype), 0.0)
        # Eq. (6) uses the signed shift before VERL's PPO ratio clamp.
        shift = safe_log - safe_old
        negative_approx_kl = shift.clamp(-20.0, 20.0)
        ratio = negative_approx_kl.exp()
        per_token_kl = (
            shift
            if cfg.kl_estimator == "k1"
            else compute_per_token_kl(safe_log, safe_old, kl_estimator=cfg.kl_estimator)
        )
        participating = active
        if cfg.dual_clip_participation_mask and clip_ratio_c is not None:
            participating = active & (shift <= math.log(clip_ratio_c))

        if rollout_ids is None:
            future_kl = compute_discounted_future_kl(
                per_token_kl,
                active,
                decay_rate=cfg.decay_rate,
                gamma=cfg.gamma,
                participation_mask=participating,
                chunk_size=cfg.chunk_size,
            )
        else:
            future_kl = compute_rollout_discounted_future_kl(
                per_token_kl,
                active,
                rollout_ids,
                decay_rate=cfg.decay_rate,
                gamma=cfg.gamma,
                participation_mask=participating,
                chunk_size=cfg.chunk_size,
                turn_gap=turn_gap,
            )

        target_max = min(torch.finfo(dtype).max, torch.finfo(out_dtype).max)
        upper_exp_input = min(cfg.max_future_kl, 0.5 * math.log(target_max))
        scaled = future_kl * cfg.future_kl_coef
        raw_weight = scaled.clamp(-min(cfg.max_future_kl, torch.finfo(dtype).max), upper_exp_input).exp()
        lower, upper = cfg.resolved_clip_bounds()
        weight = raw_weight
        if lower is not None:
            weight = weight.clamp_min(min(lower, target_max))
        if upper is not None:
            weight = weight.clamp_max(min(upper, target_max))
        clipped = active & (weight != raw_weight)

        safety_triggered = torch.zeros_like(active)
        if cfg.safety_threshold is not None:
            safety_triggered = active & (safe_adv < 0) & (shift > math.log(cfg.safety_threshold))
            weight = torch.where(safety_triggered, weight.clamp(cfg.safety_min_weight, 1.0), weight)
        weight = torch.where(active, weight, 1.0)
        return weight.to(out_dtype).detach(), {
            "future_kl": future_kl,
            "influence_weight": weight,
            "safety_triggered": safety_triggered,
            "clipped": clipped,
            "participating": participating,
            "negative_approx_kl": negative_approx_kl,
            "ratio": ratio,
        }


def compute_fipo_loss_terms(
    old_log_prob: torch.Tensor,
    log_prob: torch.Tensor,
    advantages: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    clip_ratio_low: float,
    clip_ratio_high: float,
    clip_ratio_c: float = 3.0,
    fipo_config: FIPOConfig | None = None,
    rollout_is_weights: torch.Tensor | None = None,
    rollout_ids: Any = None,
    turn_gap: int = 1,
    dp_size: int | None = 1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Apply influence to the PPO surrogate with already rollout-normalized advantages."""
    _check_shapes(log_prob, old_log_prob, advantages, response_mask)
    for name, value in (("clip_ratio_low", clip_ratio_low), ("clip_ratio_high", clip_ratio_high)):
        if _finite(name, value) < 0:
            raise ValueError(f"{name} must be non-negative")
    if dp_size is not None and (isinstance(dp_size, bool) or not isinstance(dp_size, int) or dp_size < 0):
        raise ValueError("dp_size must be a non-negative integer or None")
    if rollout_is_weights is not None and rollout_is_weights.shape not in (log_prob.shape, (log_prob.size(0), 1)):
        raise ValueError("rollout_is_weights must be 2D with shape (batch, length) or (batch, 1)")
    cfg = fipo_config or FIPOConfig()
    if cfg.use_dual_clip or cfg.dual_clip_participation_mask:
        clip_ratio_c = validate_clip_ratio_c(clip_ratio_c)

    dtype = _compute_dtype(log_prob)
    with torch.autocast(device_type=log_prob.device.type, enabled=False):
        active = response_mask > 0
        # Mask before differentiable operations: zero times NaN in backward is still NaN.
        safe_log = torch.where(active, log_prob.to(dtype), 0.0)
        safe_old = torch.where(active, old_log_prob.to(dtype), 0.0)
        safe_adv = torch.where(active, advantages.to(dtype), 0.0)
        # Preserve the input dtype for the exponent ceiling, then use the full-precision weight.
        _, stats = compute_fipo_influence(
            old_log_prob,
            log_prob,
            advantages,
            active,
            cfg,
            clip_ratio_c=clip_ratio_c,
            rollout_ids=rollout_ids,
            turn_gap=turn_gap,
        )
        delta = (safe_log - safe_old).clamp(-20.0, 20.0)
        ratio = delta.exp()
        unclipped = -safe_adv * ratio
        clipped = -safe_adv * ratio.clamp(1.0 - clip_ratio_low, 1.0 + clip_ratio_high)
        losses = torch.maximum(unclipped, clipped)
        lower_clipped = torch.zeros_like(active)
        if cfg.use_dual_clip:
            bound = -safe_adv * clip_ratio_c
            lower_clipped = (losses > bound) & (safe_adv < 0)
            losses = torch.where(safe_adv < 0, torch.minimum(bound, losses), losses)

        losses = losses * stats["influence_weight"]
        if rollout_is_weights is not None:
            safe_is = torch.where(active, rollout_is_weights.to(dtype), 0.0)
            losses = losses * safe_is
        pg_loss = torch.where(active, losses, 0.0).sum() * (dp_size or 1)

        with torch.no_grad():
            count = active.sum().clamp_min(1)

            def mean(values: torch.Tensor) -> torch.Tensor:
                return torch.where(active, values.to(dtype), 0.0).sum() / count

            metrics = {
                "actor/pg_clipfrac": mean(clipped > unclipped),
                "actor/ppo_kl": mean(-delta),
                "actor/pg_clipfrac_lower": mean(lower_clipped),
                "actor/fipo_future_kl_mean": mean(stats["future_kl"]),
                "actor/fipo_influence_weight_mean": mean(stats["influence_weight"]),
                "actor/fipo_safety_keep_ratio": 1.0 - mean(stats["safety_triggered"]),
                "actor/fipo_clipfrac": mean(stats["clipped"]),
            }
            # Transfer the scalar metrics together to avoid synchronizing once per metric.
            return pg_loss, dict(zip(metrics, torch.stack(list(metrics.values())).tolist(), strict=True))
