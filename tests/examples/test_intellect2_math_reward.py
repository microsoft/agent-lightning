# Copyright (c) Microsoft. All rights reserved.

"""The Score Centering reward must evaluate visible answers, not unfinished thoughts."""

from __future__ import annotations

import pytest

from examples.intellect2_math.agent import extract_final_answer, score_answer


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        (r"<think>Draft: \boxed{4}", None),
        (r"<Think>Draft: \boxed{4}", None),
        (r"<think >Draft: \boxed{4}", None),
        (r"<THINK>Draft: \boxed{4}</THINK>", None),
        (r"<think>Draft</THINK >Final: \boxed{4}", "4"),
        (r"Draft: \boxed{4}</Think >", None),
        (r"<thinker>Final: \boxed{4}", "4"),
        (r"<think>Draft: \boxed{4}</think>", None),
        (r"<think><think>Draft: \boxed{4}</think>\boxed{4}", None),
        (r"<think>Draft</think>\boxed{5}<think>Next draft: \boxed{4}", None),
        (r"<think>Draft: \boxed{5}</think>Final: \boxed{4}", "4"),
        (r"Draft: \boxed{5}</think>Final: \boxed{4}", "4"),
        (r"Final: \boxed{\frac{3}{4}}", r"\frac{3}{4}"),
        (r"Final: \boxed{5}. Correction: \boxed{4}", "4"),
        (r"Final: \boxed{4", None),
    ],
)
def test_extract_final_answer(completion: str, expected: str | None) -> None:
    assert extract_final_answer(completion) == expected


@pytest.mark.parametrize(
    ("completion", "expected_reward"),
    [
        (r"<think>Draft: \boxed{4}", 0.0),
        (r"<THINK>Draft: \boxed{4}</THINK>", 0.0),
        (r"<think>Draft</think >Final: \boxed{4}", 1.0),
        (r"<think><think>Draft: \boxed{4}</think>\boxed{4}", 0.0),
        (r"<think>Draft: \boxed{4}</think>", 0.0),
        (r"<think>Draft: \boxed{4}</think>Final: \boxed{5}", 0.0),
        (r"<think>Draft: \boxed{5}</think>Final: \boxed{8/2}", 1.0),
        (r"\boxed{4}", 1.0),
    ],
)
def test_score_answer(completion: str, expected_reward: float) -> None:
    pytest.importorskip("math_verify")
    assert score_answer(completion, "4") == expected_reward
