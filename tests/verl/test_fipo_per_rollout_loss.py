# Copyright (c) Microsoft. All rights reserved.

"""CPU tests for FIPO, with optional VERL integration checks."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

pytest.importorskip("torch")

import torch

from agentlightning.verl.fipo import (
    FIPO_CONFIG_ENV_VAR,
    FIPO_PER_ROLLOUT_MEAN_LOSS_MODE,
    FIPOConfig,
    KLEstimator,
    compute_discounted_future_kl,
    compute_fipo_influence,
    compute_fipo_loss_terms,
    compute_per_token_kl,
    compute_rollout_discounted_future_kl,
    validate_clip_ratio_c,
)

_HAS_VERL = importlib.util.find_spec("verl") is not None
requires_verl = pytest.mark.skipif(not _HAS_VERL, reason="verl is not installed")
_CHUNKS = (1, 3, 7, 16, 128, 512)


def test_config_round_trip_and_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    default = FIPOConfig()
    assert default.effective_gamma == 2 ** (-1 / 32)
    assert default.resolved_clip_bounds() == (1.0, 1.2)
    with pytest.raises(FrozenInstanceError):
        default.gamma = 0.0  # pyright: ignore[reportAttributeAccessIssue]
    cfg = FIPOConfig(gamma=0.0, safety_threshold=None, kl_estimator="k3", clip_range=None)
    assert cfg.effective_gamma == 0.0
    assert FIPOConfig.from_json(cfg.to_json()) == cfg
    assert FIPOConfig.from_mapping(cfg) is cfg
    assert FIPOConfig.from_mapping({"_target_": "ignored", **cfg.to_dict()}) == cfg
    assert FIPOConfig.from_mapping(None) == default
    monkeypatch.delenv(FIPO_CONFIG_ENV_VAR, raising=False)
    actor = SimpleNamespace(policy_loss={})
    assert FIPOConfig.from_actor_config(actor) == default
    monkeypatch.setenv(FIPO_CONFIG_ENV_VAR, cfg.to_json())
    assert FIPOConfig.from_actor_config(actor) == cfg
    hydra: dict[str, Any] = {"actor_rollout_ref": {"actor": actor}}
    assert FIPOConfig.from_hydra_config(hydra) == default
    hydra["agentlightning"] = {"fipo": {"gamma": 0.7}}
    assert FIPOConfig.from_hydra_config(hydra).gamma == 0.7
    actor.fipo = {"gamma": 0.4}
    assert FIPOConfig.from_actor_config(actor).gamma == FIPOConfig.from_hydra_config(hydra).gamma == 0.4
    actor.policy_loss["fipo"] = {}
    assert FIPOConfig.from_actor_config(actor) == FIPOConfig.from_hydra_config(hydra) == default
    with pytest.raises(ValueError, match="typo"):
        FIPOConfig.from_mapping({"typo": 2})
    with pytest.raises(ValueError, match="mapping"):
        FIPOConfig.from_json("[]")


def test_actor_env_blank_and_malformed(monkeypatch: pytest.MonkeyPatch) -> None:
    for blank in ("", "  \t\n"):
        monkeypatch.setenv(FIPO_CONFIG_ENV_VAR, blank)
        assert FIPOConfig.from_actor_config({}) == FIPOConfig()
    monkeypatch.setenv(FIPO_CONFIG_ENV_VAR, '{"gamma":')
    with pytest.raises(json.JSONDecodeError):
        FIPOConfig.from_actor_config({})


@pytest.mark.parametrize(
    ("options", "bounds"),
    [
        ({"clip_range": None}, (None, None)),
        ({"clip_range": 0.0}, (1.0, 1.0)),
        ({"clip_high_only": False}, (0.8, 1.2)),
        ({"clip_high_only": False, "clip_range": 2}, (0.0, 3)),
        ({"clip_low": 0.7}, (0.7, 1.2)),
        ({"clip_low": 0.4, "clip_range": None}, (0.4, None)),
        ({"clip_high": 1.3, "clip_range": None}, (1.0, 1.3)),
        ({"clip_high": 0.6, "clip_range": None, "clip_high_only": False}, (0.0, 0.6)),
        ({"clip_low": 0.2, "clip_high": 0.3}, (0.2, 0.3)),
    ],
)
def test_resolved_bounds(options: dict[str, Any], bounds: tuple[float | None, float | None]) -> None:
    assert FIPOConfig.from_mapping(options).resolved_clip_bounds() == bounds


@pytest.mark.parametrize("bad", [True, False, math.inf, -math.inf, math.nan, "1"])
def test_reject_invalid_numbers(bad: Any) -> None:
    for field in (
        "decay_rate",
        "gamma",
        "future_kl_coef",
        "clip_range",
        "clip_low",
        "clip_high",
        "safety_threshold",
        "safety_min_weight",
        "max_future_kl",
        "chunk_size",
    ):
        with pytest.raises(ValueError, match=field):
            FIPOConfig.from_mapping({field: bad})
    with pytest.raises(ValueError, match="clip_ratio_c"):
        validate_clip_ratio_c(bad)


@pytest.mark.parametrize(
    "options",
    [
        {"decay_rate": 0},
        {"gamma": -0.1},
        {"gamma": 1.1},
        {"future_kl_coef": -1},
        {"clip_range": -0.1},
        {"clip_low": -1},
        {"clip_high": -1},
        {"clip_low": 1.3},
        {"clip_high": 0.9},
        {"clip_high": 0.7, "clip_high_only": False},
        {"clip_low": 1.2, "clip_high": 1.1},
        {"safety_threshold": 0},
        {"safety_min_weight": -1},
        {"safety_min_weight": 1.1},
        {"max_future_kl": 0},
        {"chunk_size": 0},
        {"chunk_size": 1.5},
        {"kl_estimator": "other"},
        {"clip_high_only": 1},
        {"use_dual_clip": "False"},
        {"dual_clip_participation_mask": 0},
    ],
)
def test_invalid_config(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        FIPOConfig.from_mapping(options)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_estimators(dtype: torch.dtype) -> None:
    log = torch.tensor([[-100, -0.25, 0, 0.5, 100]], dtype=dtype)
    old = torch.full_like(log, 0.5)
    delta = (log.to(torch.float64 if dtype == torch.float64 else torch.float32) - 0.5).clamp(-20, 20)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(compute_per_token_kl(log, old), delta)
        k2 = compute_per_token_kl(log, old, kl_estimator="k2")
        k3 = compute_per_token_kl(log, old, kl_estimator="k3")
    torch.testing.assert_close(k2, 0.5 * delta**2)
    torch.testing.assert_close(k3, (-delta).expm1() + delta)
    assert (k2 >= 0).all() and (k3 >= 0).all() and k3.isfinite().all()
    torch.testing.assert_close(compute_per_token_kl(log, old, max_abs_log_ratio=1), delta.clamp(-1, 1))


def test_invalid_tensor_arguments() -> None:
    x = torch.ones(2, 3)
    for function in (compute_per_token_kl, compute_discounted_future_kl):
        with pytest.raises(ValueError, match="2D"):
            function(x[0], x[0])
        with pytest.raises(ValueError, match="2D"):
            function(x, x.T)
    with pytest.raises(ValueError, match="2D"):
        compute_discounted_future_kl(x, x, participation_mask=x.T)
    with pytest.raises(ValueError, match="2D"):
        compute_fipo_influence(x, x, x.T, x)
    with pytest.raises(ValueError, match="kl_estimator"):
        compute_per_token_kl(x, x, kl_estimator="bad")  # pyright: ignore[reportArgumentType]
    for limit in (0, -1, math.inf, math.nan, True):
        with pytest.raises(ValueError, match="max_abs_log_ratio"):
            compute_per_token_kl(x, x, max_abs_log_ratio=limit)
    invalid_options: list[dict[str, Any]] = [{"decay_rate": 0}, {"gamma": 1.1}, {"chunk_size": False}]
    for kwargs in invalid_options:
        with pytest.raises(ValueError):
            compute_discounted_future_kl(x, x, **kwargs)


def _matrix_reference(x: torch.Tensor, mask: torch.Tensor, participating: torch.Tensor, gamma: float) -> torch.Tensor:
    """Build the upper triangular discount matrix as a view and multiply in bounded slices."""
    length = x.size(1)
    powers = gamma ** torch.arange(length, dtype=torch.float64)
    diagonals = torch.cat((powers.new_zeros(length - 1), powers))
    reversed_rows = diagonals.unfold(0, length, 1)
    values = torch.where(mask & participating, x.double(), 0.0)
    sums = torch.cat([values @ rows.T for rows in reversed_rows.split(256)], dim=1)
    return torch.where(mask, sums.flip(1), 0.0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("length", [1, 37, 4096, 8192])
@pytest.mark.parametrize(("gamma", "decay"), [(None, 32.0), (0.0, 3.0), (1.0, 3.0), (None, 1e-6), (0.86, 3.0)])
def test_chunked_scan(dtype: torch.dtype, length: int, gamma: float | None, decay: float) -> None:
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(3, length, dtype=dtype, generator=generator) * 0.01
    mask = (torch.rand(3, 2 * length, generator=generator) > 0.25)[:, ::2]
    mask[0] = True
    mask[2, 1::3] = False
    participating = torch.rand(x.shape, generator=generator) > 0.4
    participating[0] = True
    x[~mask] = math.nan
    x[mask & ~participating] = math.inf
    expected = _matrix_reference(x, mask, participating, gamma if gamma is not None else 2 ** (-1 / decay))
    for width in _CHUNKS:
        actual = compute_discounted_future_kl(
            x, mask, gamma=gamma, decay_rate=decay, participation_mask=participating, chunk_size=width
        )
        assert actual.dtype == dtype
        assert (actual.double() - expected).abs().max() < (1e-12 if dtype == torch.float64 else 1e-6)


def test_subnormal_half_life_is_identity() -> None:
    x = torch.linspace(-1, 1, 257, dtype=torch.float64).unsqueeze(0)
    mask = torch.ones_like(x)
    actual = compute_discounted_future_kl(x, mask, decay_rate=1e-320, chunk_size=16)
    assert torch.equal(actual, x)
    # A zero-distance turn boundary still has a discount of exactly one.
    turns = compute_rollout_discounted_future_kl(
        x.repeat(2, 1), mask.repeat(2, 1), [1, 1], decay_rate=1e-320, turn_gap=0
    )
    assert turns[0, -1] == x[0, -1] + x[0, 0]


def test_scan_reproducibility() -> None:
    x = torch.randn(3, 257, dtype=torch.float64, generator=torch.Generator().manual_seed(123))
    mask = x > -1
    reference = compute_discounted_future_kl(x, mask)
    for width in _CHUNKS:
        result = compute_discounted_future_kl(x, mask, chunk_size=width)
        assert torch.equal(result, compute_discounted_future_kl(x, mask, chunk_size=width))
        torch.testing.assert_close(result, reference, rtol=0, atol=1e-12)


@pytest.mark.parametrize("shape", [(0, 8), (3, 0), (1, 1)])
def test_scan_boundary_shapes(shape: tuple[int, int]) -> None:
    x = torch.ones(shape, dtype=torch.float16)
    for result in (compute_discounted_future_kl(x, x), compute_rollout_discounted_future_kl(x, x, ["a"] * shape[0])):
        torch.testing.assert_close(result, x.float())


@pytest.mark.parametrize("gamma", [0.0, 0.7, 1.0])
def test_multi_turn_identity_and_isolation(gamma: float) -> None:
    ids = ["a", "b", "a", "b", "a", "a"]
    lengths = [3, 2, 0, 4, 1, 2]
    x = torch.arange(24, dtype=torch.float64).reshape(6, 4)
    mask = torch.arange(4) < torch.tensor(lengths)[:, None]
    participating = x != 17
    x[~mask] = math.nan
    actual = compute_rollout_discounted_future_kl(x, mask, ids, gamma=gamma, participation_mask=participating)
    for key in set(ids):
        rows = [i for i, name in enumerate(ids) if name == key]
        tokens = x[rows][mask[rows]].unsqueeze(0)
        expected = compute_discounted_future_kl(
            tokens,
            torch.ones_like(tokens),
            gamma=gamma,
            participation_mask=participating[rows][mask[rows]].unsqueeze(0),
        )
        torch.testing.assert_close(actual[rows][mask[rows]], expected[0], rtol=0, atol=1e-12)
    assert (actual[~mask] == 0).all()
    x[[1, 3]] = -100
    changed = compute_rollout_discounted_future_kl(x, mask, ids, gamma=gamma, participation_mask=participating)
    assert torch.equal(actual[[0, 2, 4, 5]], changed[[0, 2, 4, 5]])
    assert torch.equal(compute_rollout_discounted_future_kl(x, mask, range(6)), compute_discounted_future_kl(x, mask))


def test_rollout_id_containers() -> None:
    import numpy as np

    x = torch.tensor([[1.0], [2.0], [4.0]])
    ids = ["a", "b", "a"]
    for keys in (np.array(ids), np.array(ids, dtype=object), tuple(ids), torch.tensor([0, 1, 0])):
        result = compute_rollout_discounted_future_kl(x, x, keys, gamma=0.5)
        assert torch.equal(result, torch.tensor([[3.0], [2.0], [4.0]]))


def test_turn_gap_and_validation() -> None:
    x = torch.tensor([[1.0, 0, 2, 0], [0, 4, 0, 0]])
    mask = x > 0
    for gap in (0, 1, 3):
        result = compute_rollout_discounted_future_kl(x, mask, [1, 1], gamma=0.5, turn_gap=gap)
        carry = 4 * 0.5**gap
        torch.testing.assert_close(result[0], torch.tensor([1.5 + 0.25 * carry, 0, 2 + carry, 0]))
    assert compute_rollout_discounted_future_kl(x, mask, [1, 1], gamma=0, turn_gap=0)[0, 2] == 6
    with pytest.raises(ValueError, match="rollout_ids"):
        compute_rollout_discounted_future_kl(x, mask, ["a"])
    invalid_gaps: list[Any] = [-1, True, 1.5]
    for invalid in invalid_gaps:
        with pytest.raises(ValueError, match="turn_gap"):
            compute_rollout_discounted_future_kl(x, mask, ["a", "a"], turn_gap=invalid)


def test_signed_shift_and_threshold_equality() -> None:
    shift = torch.tensor([[math.log(3), -25.0, 25.0]], dtype=torch.float64)
    cfg = FIPOConfig(gamma=1, safety_threshold=3)
    args = torch.zeros_like(shift), shift, -torch.ones_like(shift), torch.ones_like(shift)
    _, stats = compute_fipo_influence(*args, cfg)
    assert stats["participating"].tolist() == [[True, True, False]]
    assert stats["safety_triggered"].tolist() == [[False, False, True]]
    assert stats["future_kl"][0, 1] == -25
    _, stats = compute_fipo_influence(*args, replace(cfg, dual_clip_participation_mask=False))
    torch.testing.assert_close(stats["future_kl"], torch.tensor([[math.log(3), 0, 25]], dtype=torch.float64))


def test_influence_safety_and_participation() -> None:
    ratio = torch.tensor([[2.5, 2.5, 4.0, 0.1]])
    adv = torch.tensor([[1.0, -1.0, -1.0, 1.0]])
    inputs = (torch.zeros_like(ratio), ratio.log().requires_grad_(), adv, torch.ones_like(ratio))
    cfg = FIPOConfig(gamma=0)
    weight, stats = compute_fipo_influence(*inputs, cfg)
    torch.testing.assert_close(weight, torch.tensor([[1.2, 1.0, 1.0, 1.0]]))
    assert not weight.requires_grad and all(not t.requires_grad for t in stats.values())
    assert stats["participating"].tolist() == [[True, True, False, True]]
    assert stats["safety_triggered"].tolist() == [[False, True, True, False]]
    assert stats["clipped"].tolist() == [[True, True, False, True]]
    assert stats["future_kl"][0, 2] == 0
    unmasked = replace(cfg, dual_clip_participation_mask=False, safety_threshold=None)
    weight, stats = compute_fipo_influence(*inputs, unmasked)
    torch.testing.assert_close(weight, torch.tensor([[1.2, 1.2, 1.2, 1.0]]))
    assert stats["participating"].all() and not stats["safety_triggered"].any()
    # A large negative future log ratio would otherwise push the weight below the safety floor.
    weight, _ = compute_fipo_influence(*inputs, FIPOConfig(gamma=1, clip_range=None))
    torch.testing.assert_close(weight, torch.tensor([[0.625, 0.8, 0.8, 0.1]]))


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"clip_high_only": False}, [0.8, 1.2]),
        ({"clip_low": 0.7, "clip_high": 1.5}, [0.7, 1.5]),
        ({"clip_range": None}, [0.5, 2.0]),
        ({"clip_range": None, "clip_low": 0.9}, [0.9, 2.0]),
        ({"clip_range": None, "clip_high": 1.6}, [1.0, 1.6]),
        ({"clip_range": 0.0}, [1.0, 1.0]),
        ({"future_kl_coef": 0.0}, [1.0, 1.0]),
    ],
)
def test_influence_bounds(options: dict[str, Any], expected: list[float]) -> None:
    x = torch.tensor([[0.5, 2.0]])
    weight, _ = compute_fipo_influence(torch.zeros_like(x), x.log(), x, x, FIPOConfig(gamma=0, **options))
    torch.testing.assert_close(weight, torch.tensor([expected]))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_exponent_ceiling_and_masked_nan(dtype: torch.dtype) -> None:
    x = torch.full((2, 16), 100.0, dtype=dtype)
    x[:, -1] = math.nan
    mask = x > 0
    cfg = FIPOConfig(clip_range=None, max_future_kl=100, gamma=1, dual_clip_participation_mask=False)
    weight, stats = compute_fipo_influence(torch.zeros_like(x), x, x, mask, cfg)
    assert weight.dtype == dtype
    compute_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    assert stats["influence_weight"].dtype == compute_dtype
    assert weight.isfinite().all() and (weight[:, -1] == 1).all()
    assert all(t.isfinite().all() for t in stats.values())
    assert (stats["future_kl"][:, -1] == 0).all()
    ceiling = min(100, 0.5 * math.log(torch.finfo(dtype).max))
    assert weight[0, 0].item() == pytest.approx(math.exp(ceiling), rel=0.005)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_long_unclipped_loss_backward(dtype: torch.dtype) -> None:
    log = torch.full((1, 4096), 0.1, dtype=dtype, requires_grad=True)
    args = torch.zeros_like(log), log, -torch.ones_like(log), torch.ones_like(log)
    cfg = FIPOConfig(gamma=1, max_future_kl=100.0, clip_range=None)
    weight, stats = compute_fipo_influence(*args, cfg)
    loss, metrics = compute_fipo_loss_terms(*args, clip_ratio_low=0.2, clip_ratio_high=0.2, fipo_config=cfg)
    assert weight.isfinite().all() and loss.isfinite()
    assert metrics["actor/fipo_influence_weight_mean"] == pytest.approx(stats["influence_weight"].mean().item())
    (grad,) = torch.autograd.grad(loss, log)
    assert grad.isfinite().all() and (grad > 0).all()


def test_clip_ratio_validation_depends_on_enabled_features() -> None:
    x = torch.ones(1, 2)
    with pytest.raises(ValueError, match="clip_ratio_c"):
        compute_fipo_influence(x, x, x, x, clip_ratio_c=1.0)
    _, stats = compute_fipo_influence(x, x * 3, x, x, clip_ratio_c=None)
    assert stats["participating"].all()
    for dual, participation in ((True, False), (False, True)):
        cfg = FIPOConfig(use_dual_clip=dual, dual_clip_participation_mask=participation)
        with pytest.raises(ValueError, match="clip_ratio_c"):
            compute_fipo_loss_terms(
                x, x, x, x, clip_ratio_low=0.2, clip_ratio_high=0.2, clip_ratio_c=1, fipo_config=cfg
            )


def test_loss_weights_and_scaling_validation() -> None:
    x = torch.ones(2, 3)
    weights = torch.tensor([[0.5], [2.0]])
    options: dict[str, Any] = {"clip_ratio_low": 0, "clip_ratio_high": 0}
    for size in (None, 0, 1, 2):
        loss, _ = compute_fipo_loss_terms(x, x, x, x, **options, rollout_is_weights=weights, dp_size=size)
        assert loss == -7.5 * (size or 1)
    for shape in ((2,), (3,), (1, 3), (2, 2), (2, 1, 1)):
        with pytest.raises(ValueError, match="rollout_is_weights"):
            compute_fipo_loss_terms(x, x, x, x, **options, rollout_is_weights=torch.ones(shape))
    for name in ("clip_ratio_low", "clip_ratio_high", "dp_size"):
        for bad in (-1, True, False, math.inf, math.nan, "1"):
            with pytest.raises(ValueError, match=name):
                compute_fipo_loss_terms(x, x, x, x, **{**options, name: bad})
    with pytest.raises(ValueError, match="dp_size"):
        compute_fipo_loss_terms(x, x, x, x, **{**options, "dp_size": 1.5})


@pytest.mark.parametrize(
    "neutral", [FIPOConfig(future_kl_coef=0, safety_threshold=None), FIPOConfig(clip_range=0, safety_threshold=None)]
)
@pytest.mark.parametrize("dual", [True, False])
def test_ppo_recovery_and_scaling(neutral: FIPOConfig, dual: bool) -> None:
    ratios = torch.tensor([[1.5, 0.5, 4.0, 1.0]], dtype=torch.float64)
    is_weights = torch.tensor([[0.5, 0.25, 1.0, 1.0]])
    loss, metrics = compute_fipo_loss_terms(
        torch.zeros_like(ratios),
        ratios.log(),
        torch.tensor([[1, -1, -1, 1]]),
        torch.tensor([[1, 1, 1, 0]]),
        clip_ratio_low=0.1,
        clip_ratio_high=0.3,
        rollout_is_weights=is_weights,
        fipo_config=replace(neutral, use_dual_clip=dual),
        dp_size=3,
    )
    assert loss.item() == pytest.approx((-1.3 * 0.5 + 0.9 * 0.25 + (3 if dual else 4)) * 3)
    assert metrics["actor/pg_clipfrac"] == pytest.approx(2 / 3)
    assert metrics["actor/pg_clipfrac_lower"] == pytest.approx(1 / 3 if dual else 0)
    assert metrics["actor/ppo_kl"] == pytest.approx(-math.log(3) / 3)
    assert metrics["actor/fipo_influence_weight_mean"] == 1.0


def test_fixed_influence_gradcheck(monkeypatch: pytest.MonkeyPatch) -> None:
    from agentlightning.verl import fipo

    log = torch.tensor([[0.03, -0.02, 0.07]], dtype=torch.float64, requires_grad=True)
    old, mask = torch.zeros_like(log), torch.ones_like(log)
    adv = torch.tensor([[2.0, -1.0, 0.0]], dtype=torch.float64)
    cfg = FIPOConfig(gamma=0.5, clip_range=None)

    def loss_at(value: torch.Tensor) -> torch.Tensor:
        loss, _ = compute_fipo_loss_terms(
            old, value, adv, mask, clip_ratio_low=0.2, clip_ratio_high=0.2, fipo_config=cfg
        )
        return loss

    fixed = compute_fipo_influence(old, log, adv, mask, cfg)
    loss = loss_at(log)
    assert loss_at(log + torch.tensor([[0, 0, 0.1]])) != loss
    (grad,) = torch.autograd.grad(loss, log)
    torch.testing.assert_close(grad, -adv * log.exp() * fixed[0], rtol=0, atol=1e-14)
    assert grad[0, 2] == 0
    # Detach stops autograd, but finite differences would still recompute the weights.
    monkeypatch.setattr(fipo, "compute_fipo_influence", lambda *args, **kwargs: fixed)
    assert torch.autograd.gradcheck(loss_at, (log,), eps=1e-6, atol=1e-5, rtol=0)


def test_detached_cross_turn_gradient() -> None:
    log = torch.tensor([[0.05], [0.1]], dtype=torch.float64, requires_grad=True)
    loss, metrics = compute_fipo_loss_terms(
        torch.zeros_like(log),
        log,
        torch.tensor([[2.0], [0.0]]),
        torch.ones_like(log),
        clip_ratio_low=0.2,
        clip_ratio_high=0.2,
        fipo_config=FIPOConfig(gamma=0.5),
        rollout_ids=["a", "a"],
        turn_gap=2,
    )
    # The first weight depends on the second log probability in the forward pass only.
    expected = -2 * math.exp(0.05) * math.exp(0.05 + 0.25 * 0.1)
    assert loss.item() == pytest.approx(expected)
    assert metrics["actor/fipo_future_kl_mean"] == pytest.approx(0.0875)
    (grad,) = torch.autograd.grad(loss, log)
    torch.testing.assert_close(grad, torch.tensor([[expected], [0.0]], dtype=torch.float64), atol=1e-14, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("empty", [False, True])
def test_masked_loss_backward(dtype: torch.dtype, empty: bool) -> None:
    mask = torch.tensor([[not empty, False, not empty]])
    inputs = [
        torch.full(mask.shape, value, dtype=dtype).masked_fill(~mask, math.nan).requires_grad_()
        for value in (0.0, 0.1, -1.0, 0.5)
    ]
    old, log, adv, is_weights = inputs
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss, metrics = compute_fipo_loss_terms(
            old, log, adv, mask, clip_ratio_low=0.2, clip_ratio_high=0.2, rollout_is_weights=is_weights
        )
    assert loss.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert loss.isfinite() and all(math.isfinite(v) for v in metrics.values())
    if empty:
        assert loss == 0 and metrics["actor/fipo_safety_keep_ratio"] == 1.0
        assert sum(metrics.values()) == 1.0
    loss.backward()
    for tensor in inputs:
        assert tensor.grad is not None and tensor.grad.isfinite().all()
        assert (tensor.grad[~mask] == 0).all()


@pytest.mark.parametrize("seed", range(9))
def test_randomized_loss_and_gradient(seed: int) -> None:
    gen = torch.Generator().manual_seed(seed)
    old, log, adv = torch.randn(3, 4, 17, generator=gen, dtype=torch.float64).unbind()
    log.requires_grad_()
    mask = torch.rand(log.shape, generator=gen) > 0.25
    estimators: tuple[KLEstimator, ...] = ("k1", "k2", "k3")
    cfg = FIPOConfig(
        gamma=0.91,
        kl_estimator=estimators[seed % 3],
        chunk_size=_CHUNKS[seed % len(_CHUNKS)],
        clip_high_only=False,
        use_dual_clip=bool(seed % 2),
        dual_clip_participation_mask=seed % 4 != 0,
    )
    loss, metrics = compute_fipo_loss_terms(
        old, log, adv, mask, clip_ratio_low=0.15, clip_ratio_high=0.25, fipo_config=cfg
    )
    ratio = (log - old).exp()
    with torch.no_grad():
        delta = log - old
        kl = {"k1": delta, "k2": delta**2 / 2, "k3": (-delta).expm1() + delta}[cfg.kl_estimator]
        future = _matrix_reference(kl, mask, ratio <= 3 if cfg.dual_clip_participation_mask else mask, 0.91)
        raw = future.clamp(-20, 20).exp()
        unsafe = (adv < 0) & (ratio > 2)
        weight = torch.where(unsafe, raw.clamp(0.8, 1), raw.clamp(0.8, 1.2))
        assert metrics["actor/fipo_safety_keep_ratio"] == pytest.approx((~unsafe[mask]).double().mean().item())
        assert metrics["actor/fipo_clipfrac"] == pytest.approx(((raw < 0.8) | (raw > 1.2))[mask].double().mean().item())
        assert metrics["actor/fipo_influence_weight_mean"] == pytest.approx(weight[mask].mean().item())
    neg_ratio = ratio.clamp_min(0.85)
    if cfg.use_dual_clip:
        neg_ratio = neg_ratio.clamp_max(3.0)
    expected = (-adv * weight * torch.where(adv < 0, neg_ratio, ratio.clamp_max(1.25)))[mask].sum()
    torch.testing.assert_close(loss, expected, atol=1e-12, rtol=0)
    torch.testing.assert_close(torch.autograd.grad(loss, log), torch.autograd.grad(expected, log), atol=1e-12, rtol=0)


def test_default_yaml() -> None:
    from omegaconf import OmegaConf

    config_path = Path(__file__).resolve().parents[2] / "agentlightning" / "verl" / "config.yaml"
    config = OmegaConf.load(config_path)
    assert dict(config.actor_rollout_ref.actor.policy_loss) == {"loss_mode": "per_rollout_mean"}
    assert dict(config.agentlightning.fipo) == FIPOConfig().to_dict()
    assert FIPOConfig.from_hydra_config(config) == FIPOConfig()


@requires_verl
@pytest.mark.parametrize("source", ["policy_loss", "actor", "env"])
def test_registered_loss_recovers_ppo(monkeypatch: pytest.MonkeyPatch, source: str) -> None:
    from omegaconf import OmegaConf
    from verl.trainer.ppo.core_algos import POLICY_LOSS_REGISTRY

    from agentlightning.verl.per_rollout_loss import (
        compute_policy_loss_fipo_per_rollout_mean,
        compute_policy_loss_per_rollout_mean,
        register_in_worker,
    )

    # VERL's optional server module requires a GPU engine even at import time.
    monkeypatch.setitem(sys.modules, "verl.workers.rollout.vllm_rollout.vllm_async_server", None)
    register_in_worker()
    assert POLICY_LOSS_REGISTRY[FIPO_PER_ROLLOUT_MEAN_LOSS_MODE] is compute_policy_loss_fipo_per_rollout_mean
    config: Any = OmegaConf.create(
        {
            "clip_ratio": 0.2,
            "clip_ratio_low": None,
            "clip_ratio_high": 0.1,
            "clip_ratio_c": 2.5,
            "global_batch_info": {"dp_size": 2},
            "policy_loss": {"loss_mode": FIPO_PER_ROLLOUT_MEAN_LOSS_MODE},
        }
    )
    neutral = FIPOConfig(future_kl_coef=0, safety_threshold=None)
    monkeypatch.setenv(FIPO_CONFIG_ENV_VAR, neutral.to_json() if source == "env" else FIPOConfig().to_json())
    if source == "policy_loss":
        config.fipo = FIPOConfig().to_dict()
        config.policy_loss.fipo = neutral.to_dict()
    elif source == "actor":
        config.fipo = neutral.to_dict()
    log = torch.tensor([[0.05, -0.5, 0.3], [1.5, 0.5, 0.1]], requires_grad=True)
    args = (
        torch.zeros_like(log),
        log,
        torch.tensor([[1, -1, 2], [-1, -2, 1.0]]),
        torch.tensor([[1, 1, 0], [1, 1, 1]]),
        "token-mean",
        config,
        torch.tensor([[1, 1, 0], [0.5, 1, 2.0]]),
    )
    actual, metrics = compute_policy_loss_fipo_per_rollout_mean(*args)
    expected, ppo_metrics = compute_policy_loss_per_rollout_mean(*args)
    assert torch.equal(actual, expected)
    assert torch.equal(torch.autograd.grad(actual, log)[0], torch.autograd.grad(expected, log)[0])
    assert all(metrics[name] == value for name, value in ppo_metrics.items())
    assert metrics["actor/fipo_influence_weight_mean"] == 1.0
    assert config.global_batch_info == {"dp_size": 2}


@requires_verl
def test_strict_actor_config_and_entropy_loss(monkeypatch: pytest.MonkeyPatch) -> None:
    from tensordict import TensorDict
    from verl.workers.config.actor import ActorConfig, PolicyLossConfig
    from verl.workers.utils.losses import ppo_loss

    from agentlightning.verl.per_rollout_loss import FIPO_PER_ROLLOUT_MEAN_LOSS_MODE as mode

    config = ActorConfig(
        strategy="fsdp",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        policy_loss=PolicyLossConfig(loss_mode=mode),
        entropy_coeff=0.1,
    )
    monkeypatch.setenv(FIPO_CONFIG_ENV_VAR, FIPOConfig(gamma=0.0, future_kl_coef=0.5).to_json())
    data = TensorDict(
        {
            "prompts": torch.ones(1, 1, dtype=torch.long),
            "responses": torch.ones(1, 2, dtype=torch.long),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "response_mask": torch.ones(1, 2, dtype=torch.bool),
            "old_log_probs": torch.zeros(1, 2),
            "advantages": torch.ones(1, 2),
        },
        batch_size=[1],
    )
    data.set_non_tensor("dp_size", 1)
    data.set_non_tensor("batch_num_tokens", 2)
    data.set_non_tensor("global_batch_size", 1)
    output = {"log_probs": torch.tensor([0.1, 0.0, 0.0]), "entropy": torch.ones(3)}
    loss, metrics = ppo_loss(config, output, data)
    assert loss.item() == pytest.approx(-math.exp(0.15) - 1.0 - 0.1)
    assert "actor/fipo_future_kl_mean" in metrics and "actor/entropy_loss" in metrics
    assert "fipo" not in config.global_batch_info


@requires_verl
@pytest.mark.parametrize("missing_ids", [False, True])
def test_trainer_normalizes_fipo(monkeypatch: pytest.MonkeyPatch, missing_ids: bool) -> None:
    import numpy as np
    from omegaconf import OmegaConf
    from verl import DataProto

    from agentlightning.verl import trainer

    mask = torch.tensor([[1, 1], [1, 0], [1, 0]])
    batch = DataProto.from_single_dict(
        {
            "response_mask": mask,
            "attention_mask": mask,
            "advantages": torch.ones(3, 2),
            "token_level_scores": torch.ones(3, 2),
        }
    )
    if not missing_ids:
        batch.non_tensor_batch["rollout_id_list"] = np.array(["a", "a", "b"], dtype=object)
    runner = Mock(use_reference_policy=False, use_critic=False, global_steps=1)
    runner.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {"policy_loss": {"loss_mode": FIPO_PER_ROLLOUT_MEAN_LOSS_MODE}, "ppo_mini_batch_size": 3},
                "rollout": {"n": 1, "temperature": 1.0},
            },
            "trainer": {"balance_batch": False, "critic_warmup": 2},
            "algorithm": {"adv_estimator": "grpo", "gamma": 1, "lam": 1, "use_kl_in_reward": False},
            "agentlightning": {},
        }
    )
    runner._next_train_batch_dict_for_rollout.return_value = {"fake_ids": torch.ones(3, 1)}
    runner._get_gen_batch.side_effect = lambda batch: batch
    runner._rollout.return_value = (batch, {})
    runner._compute_old_log_prob.return_value = (DataProto.from_single_dict({"old_log_probs": torch.zeros(3, 2)}), 0)
    monkeypatch.setattr(trainer, "compute_advantage", lambda batch, **kwargs: batch)
    monkeypatch.setattr(trainer, "compute_data_metrics", lambda **kwargs: {})
    step = trainer.AgentLightningRayPPOTrainer._train_step
    if missing_ids:
        with pytest.raises(RuntimeError, match="fipo_per_rollout_mean loss requires rollout_id_list"):
            step(runner, {}, False)
    else:
        result = step(runner, {}, False)
        assert result is not None and result[1].batch is not None
        torch.testing.assert_close(result[1].batch["advantages"][:, 0], torch.tensor([1 / 9, 1 / 9, 1 / 3]))


@requires_verl
def test_run_ppo_environment_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    from omegaconf import OmegaConf
    from verl.trainer import main_ppo

    from agentlightning.verl import entrypoint

    config: Any = OmegaConf.create(
        {
            "data": {"val_batch_size": None},
            "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": FIPO_PER_ROLLOUT_MEAN_LOSS_MODE}}},
            "agentlightning": {"fipo": {"gamma": 2}},
            "ray_kwargs": {"ray_init": {"runtime_env": {"env_vars": {"USER_VAR": "yes", "SHARED": "user"}}}},
        }
    )
    ray = Mock()
    ray.is_initialized.return_value = False
    monkeypatch.setattr(entrypoint, "ray", ray)
    defaults = {"env_vars": {"DEFAULT": "yes", "SHARED": "default"}}
    monkeypatch.setattr(main_ppo, "get_ppo_ray_runtime_env", lambda: defaults)
    with pytest.raises(ValueError, match="gamma"):
        entrypoint.run_ppo(config, [{}], [{}])
    ray.init.assert_not_called()
    # Exercise the remote method locally, before it constructs any model workers.
    actor_class: Any = entrypoint._AglTaskRunner
    with pytest.raises(ValueError, match="gamma"):
        actor_class.__ray_metadata__.modified_class.run(Mock(), config, [{}], [{}])

    runner_cls = Mock()
    monkeypatch.setattr(entrypoint, "_AglTaskRunner", runner_cls)
    config.agentlightning.fipo.gamma = 0.75
    entrypoint.run_ppo(config, [{}], [{}])
    runtime_env = ray.init.call_args.kwargs["runtime_env"]
    assert runtime_env["worker_process_setup_hook"] == "agentlightning.verl.per_rollout_loss.register_in_worker"
    assert FIPO_CONFIG_ENV_VAR not in runtime_env.get("env_vars", {})
    assert FIPO_CONFIG_ENV_VAR not in defaults["env_vars"]
    runner_cls.options.assert_called_once_with(
        runtime_env={"env_vars": {FIPO_CONFIG_ENV_VAR: FIPOConfig(gamma=0.75).to_json()}}
    )
    runner_cls.options.return_value.remote.assert_called_once_with()
    runner_cls.remote.assert_not_called()

    runner_cls.reset_mock()
    config.actor_rollout_ref.actor.policy_loss.loss_mode = "per_rollout_mean"
    config.agentlightning.fipo.gamma = 2
    entrypoint.run_ppo(config, [{}], [{}])
    assert ray.init.call_args.kwargs["runtime_env"]["env_vars"] == {"USER_VAR": "yes", "SHARED": "user"}
    runner_cls.options.assert_not_called()
    runner_cls.remote.assert_called_once_with()


@requires_verl
def test_run_ppo_already_initialized_ray_and_sequential_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    from omegaconf import OmegaConf
    from verl.trainer import main_ppo

    from agentlightning.verl import entrypoint

    initialized = False

    def init_ray(**kwargs: Any) -> None:
        nonlocal initialized
        initialized = True

    ray = Mock()
    ray.is_initialized.side_effect = lambda: initialized
    ray.init.side_effect = init_ray
    monkeypatch.setattr(entrypoint, "ray", ray)
    monkeypatch.setattr(main_ppo, "get_ppo_ray_runtime_env", lambda: {"env_vars": {"DEFAULT": "yes"}})

    runner_cls = Mock()
    monkeypatch.setattr(entrypoint, "_AglTaskRunner", runner_cls)

    def _make_config(loss_mode: str, **fipo_overrides: Any) -> Any:
        return OmegaConf.create(
            {
                "data": {"val_batch_size": None},
                "actor_rollout_ref": {"actor": {"policy_loss": {"loss_mode": loss_mode}}},
                "agentlightning": {"fipo": fipo_overrides},
                "ray_kwargs": {"ray_init": {}},
            }
        )

    # Run 1 (cold Ray init): FIPO settings are scoped to Run 1's task runner, not ray.init.
    entrypoint.run_ppo(_make_config(FIPO_PER_ROLLOUT_MEAN_LOSS_MODE, future_kl_coef=0.5), [{}], [{}])
    assert ray.init.call_count == 1
    assert FIPO_CONFIG_ENV_VAR not in ray.init.call_args.kwargs["runtime_env"].get("env_vars", {})
    assert runner_cls.options.call_args.kwargs == {
        "runtime_env": {"env_vars": {FIPO_CONFIG_ENV_VAR: FIPOConfig(future_kl_coef=0.5).to_json()}}
    }
    runner_cls.options.return_value.remote.assert_called_once_with()

    # Run 2 (Ray already initialized): receives Run 2's settings, never Run 1's stale 0.5.
    runner_cls.reset_mock()
    entrypoint.run_ppo(_make_config(FIPO_PER_ROLLOUT_MEAN_LOSS_MODE, future_kl_coef=1.5), [{}], [{}])
    assert ray.init.call_count == 1
    runner_cls.options.assert_called_once_with(
        runtime_env={"env_vars": {FIPO_CONFIG_ENV_VAR: FIPOConfig(future_kl_coef=1.5).to_json()}}
    )
    runner_cls.options.return_value.remote.assert_called_once_with()

    # Run 3 (non-FIPO after FIPO with Ray already initialized): no FIPO runtime_env override.
    runner_cls.reset_mock()
    entrypoint.run_ppo(_make_config("per_rollout_mean", future_kl_coef=-1.0), [{}], [{}])
    assert ray.init.call_count == 1
    runner_cls.options.assert_not_called()
    runner_cls.remote.assert_called_once_with()
