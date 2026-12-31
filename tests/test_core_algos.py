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

from verl.trainer.core_algos import (
    compute_gae_advantage_return,
    compute_grpo_outcome_advantage,
    compute_grpo_passk_outcome_advantage,
    compute_kl,
    compute_policy_loss,
    compute_rloo_outcome_advantage,
)
from verl.utils import torch_functional as VF


def _compute_gae_single_sample(token_level_rewards, values, response_mask, gamma, lam):
    nextvalues = torch.zeros(1)
    lastgaelam = torch.zeros(1)
    advantages_reversed = []
    for t in reversed(range(token_level_rewards.shape[-1])):
        delta = token_level_rewards[:, t] + gamma * nextvalues - values[:, t]
        gaelam = delta + gamma * lam * lastgaelam
        if response_mask[:, t]:
            nextvalues = values[:, t]
            lastgaelam = gaelam

        advantages_reversed.append(lastgaelam)

    advantages = torch.stack(advantages_reversed[::-1], dim=1)
    return advantages, advantages + values


def test_compute_gae_advantage_return_with_batch_and_padding():
    torch.manual_seed(0)
    rewards = torch.zeros(4, 6)
    rewards[:, -1] = torch.randn(4)
    values = torch.randn(4, 6)
    response_mask = torch.tensor(
        [[1, 1, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0], [1, 0, 0, 0, 0, 0]], dtype=torch.float32
    )

    advantages, returns = compute_gae_advantage_return(rewards, values, response_mask, gamma=0.9, lam=0.95)
    assert advantages.shape == rewards.shape
    assert returns.shape == rewards.shape

    raw_advantages = returns - values
    for i in range(rewards.shape[0]):
        expected_advantages, expected_returns = _compute_gae_single_sample(
            rewards[i : i + 1], values[i : i + 1], response_mask[i : i + 1], gamma=0.9, lam=0.95
        )
        torch.testing.assert_close(raw_advantages[i], expected_advantages[0])
        torch.testing.assert_close(returns[i], expected_returns[0])

    torch.testing.assert_close(advantages, VF.masked_whiten(raw_advantages, response_mask))


def test_compute_gae_advantage_return_with_single_sample_and_trailing_padding():
    rewards = torch.zeros(1, 4)
    rewards[0, 1] = 1.0
    values = torch.randn(1, 4)
    response_mask = torch.tensor([[1.0, 1.0, 0.0, 0.0]])

    advantages, returns = compute_gae_advantage_return(rewards, values, response_mask, gamma=1.0, lam=0.95)
    assert advantages.shape == rewards.shape
    assert returns.shape == rewards.shape


@pytest.mark.parametrize("kl_penalty", ["kl", "abs", "mse", "low_var_kl", "full"])
def test_compute_kl_preserves_token_shape(kl_penalty: str):
    log_probs = torch.log_softmax(torch.randn(2, 4, 6), dim=-1)[..., 0]
    ref_log_probs = torch.log_softmax(torch.randn(2, 4, 6), dim=-1)[..., 0]

    kl = compute_kl(log_probs, ref_log_probs, kl_penalty=kl_penalty)
    assert kl.shape == log_probs.shape
    assert torch.isfinite(kl).all()


def test_compute_policy_loss_rejects_unknown_loss_type():
    old_log_probs = torch.zeros(2, 3)
    log_probs = torch.zeros(2, 3, requires_grad=True)
    advantages = torch.ones(2, 3)
    response_mask = torch.ones(2, 3)

    with pytest.raises(ValueError, match="Unknown loss_type"):
        compute_policy_loss(
            old_log_probs=old_log_probs,
            log_probs=log_probs,
            advantages=advantages,
            response_mask=response_mask,
            clip_ratio_low=0.2,
            clip_ratio_high=0.28,
            clip_ratio_dual=3.0,
            tau_positive=1.0,
            tau_negative=1.05,
            loss_type="gspo_tokn",
            loss_avg_mode="token",
        )


def test_compute_policy_loss_rejects_non_positive_sapo_tau():
    old_log_probs = torch.zeros(2, 3)
    log_probs = torch.zeros(2, 3, requires_grad=True)
    advantages = torch.ones(2, 3)
    response_mask = torch.ones(2, 3)

    with pytest.raises(ValueError, match="SAPO requires positive"):
        compute_policy_loss(
            old_log_probs=old_log_probs,
            log_probs=log_probs,
            advantages=advantages,
            response_mask=response_mask,
            clip_ratio_low=0.2,
            clip_ratio_high=0.28,
            clip_ratio_dual=3.0,
            tau_positive=0.0,
            tau_negative=1.05,
            loss_type="sapo",
            loss_avg_mode="token",
        )


@pytest.mark.parametrize(
    "compute_fn",
    [compute_grpo_outcome_advantage, compute_grpo_passk_outcome_advantage, compute_rloo_outcome_advantage],
)
def test_outcome_advantages_accept_tensor_index(compute_fn):
    rewards = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0], [3.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    response_mask = torch.ones(4, 4)

    expected, _ = compute_fn(rewards.clone(), response_mask, [0, 0, 1, 1])
    actual_tensor, _ = compute_fn(rewards.clone(), response_mask, torch.tensor([0, 0, 1, 1]))
    actual_numpy, _ = compute_fn(rewards.clone(), response_mask, np.array([0, 0, 1, 1]))

    torch.testing.assert_close(actual_tensor, expected)
    torch.testing.assert_close(actual_numpy, expected)
