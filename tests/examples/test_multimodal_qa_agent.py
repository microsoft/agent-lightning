# Copyright (c) Microsoft. All rights reserved.

import pytest

from examples.multimodal_qa.multimodal_qa_agent import extract_first_integer


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("3", "3"),
        ("I count 3. There are 2 other shapes.", "3"),
        ("There are 3, all red.", "3"),
        ("**+03**", "3"),
        ("03", "3"),
        ("0", "0"),
        ("No circles", None),
    ],
)
def test_extract_first_circle_count(reply: str, expected: str | None) -> None:
    assert extract_first_integer(reply) == expected


@pytest.mark.parametrize(
    "number",
    [
        "-3",
        "\N{MINUS SIGN}3",
        "3.5",
        ".3",
        "3/4",
        "3,000",
        "3e2",
        "3%",
        "3 / 4",
        "3.5 or 3",
        "3/-4",
        "3/.4",
        "3\N{FRACTION SLASH}4",
        "3 1/2",
        "3e\N{MINUS SIGN}2",
        "3 1/2 or 3",
    ],
)
def test_invalid_count_cannot_earn_reward_from_a_digit_or_later_guess(number: str) -> None:
    assert extract_first_integer(number) is None
