# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch

from verl.protocol import DataProto
from verl.trainer.ray_trainer import RayPPOTrainer


@pytest.mark.parametrize("max_tries", [2, 3])
def test_online_filtering_retries_empty_rollouts(max_tries):
    trainer = Mock()
    trainer.config.algorithm.online_filtering = True
    trainer.config.algorithm.filter_key = "accuracy"
    trainer.config.algorithm.filter_low = 0.01
    trainer.config.algorithm.filter_high = 0.99
    trainer.config.worker.rollout.n = 2
    trainer.config.data.rollout_batch_size = 2
    trainer.config.trainer.max_try_make_batch = max_tries
    trainer.data_iterator = iter(
        {
            "input_ids": torch.tensor([[i]]),
            "attention_mask": torch.ones(1, 1),
            "position_ids": torch.zeros(1, 1),
            "raw_prompt_ids": np.array([[i]], dtype=object),
            "ground_truth": np.array([str(i)], dtype=object),
        }
        for i in range(3)
    )
    trainer.actor_rollout_ref_wg.generate_sequences.side_effect = [
        DataProto.from_dict(tensors={"responses": torch.tensor([[i], [i]])}) for i in range(3)
    ]
    rewards = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0]]
    with patch(
        "verl.trainer.ray_trainer.ray.get",
        side_effect=[(torch.tensor(scores).unsqueeze(-1), {"accuracy": scores}) for scores in rewards],
    ):
        if max_tries == 2:
            with pytest.raises(RuntimeError, match="max_try_make_batch"):
                RayPPOTrainer._make_batch_data(trainer, {})
            return
        batch = RayPPOTrainer._make_batch_data(trainer, {})

    assert batch.non_tensor_batch["ground_truth"].tolist() == ["0", "0", "2", "2"]
    assert batch.batch["token_level_scores"].flatten().tolist() == [0.0, 1.0, 1.0, 0.0]
