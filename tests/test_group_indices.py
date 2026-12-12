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

import numpy as np
import pytest
import torch

from verl.trainer.core_algos import compute_advantage_return


@pytest.mark.parametrize("estimator", ["grpo", "grpo_passk", "rloo"])
def test_tensor_indices_group_the_same_responses_as_trainer_uids(estimator):
    rewards = torch.tensor([[1.0], [0.0], [0.0], [1.0]])
    inputs = {"token_level_rewards": rewards, "response_mask": torch.ones_like(rewards)}
    # The trainer uses NumPy string UIDs, while the estimators also accept a 1D tensor.
    by_uid = compute_advantage_return(estimator, index=np.array(["a", "b", "a", "b"]), **inputs)
    by_tensor = compute_advantage_return(estimator, index=torch.tensor([2, 7, 2, 7]), **inputs)
    torch.testing.assert_close(by_tensor, by_uid)
    advantages, _ = by_tensor
    assert advantages[0] > 0 and advantages[3] > 0
    assert advantages[1] <= 0 and advantages[2] <= 0
