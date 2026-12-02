# Copyright (c) Microsoft. All rights reserved.

from verl.utils.dataset.rl_dataset import collate_fn

from agentlightning.verl.dataset import LoadedDataset


def test_loaded_dataset_preserves_fields_first_seen_in_later_rows() -> None:
    dataset = LoadedDataset(
        [
            {"question": "What is 1 + 1?"},
            {"question": "What is 1 + 2?", "hint": "Start at 1.", "extra_info": {"index": 9}},
        ]
    )

    batch = collate_fn([dataset[0], dataset[1]])

    assert batch["hint"].tolist() == [None, "Start at 1."]
    assert batch["index"].tolist() == [0, 9]
