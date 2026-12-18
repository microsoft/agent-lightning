# Copyright (c) Microsoft. All rights reserved.

import httpx
import pytest

from examples.gsm8k import gsm8k_agent


@pytest.mark.parametrize(
    ("prediction", "reward"),
    [
        ("### ANSWER: 18 ###", 1.0),
        ("### ANSWER: 18 ###\nCorrection: ### ANSWER: 21 ###", 0.0),
        ("### ANSWER: 21 ###\nCorrection: ### ANSWER: 18 ###", 1.0),
        ("<think>### ANSWER: 18 ###</think>\nThe result is 21.", 0.0),
        ("<think>### ANSWER: 21 ###</think>\nThe result is 18.", 1.0),
        ("<think>### ANSWER: 18 ###", 0.0),
        ("The result is 21. <think>### ANSWER: 18 ###", 0.0),
        ("### ANSWER: 18 ###\n<think>Checking.</think>", 1.0),
        ("### ANSWER: 18 ###</think>\nThe result is 21.", 0.0),
        ("Rechecking the total gives 18.", 1.0),
    ],
)
def test_post_reward_scores_final_response(monkeypatch, prediction, reward):
    posted = []

    def capture(url, *, json, **kwargs):
        posted.append(json["data"]["value"])
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(gsm8k_agent.httpx, "post", capture)
    gsm8k_agent.post_reward(
        event_url="http://localhost/rewards", agl_key="test", prediction=prediction, answer="Working steps.\n#### 18"
    )
    assert posted == [reward]
