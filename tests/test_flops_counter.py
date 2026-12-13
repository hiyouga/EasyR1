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

from unittest.mock import patch

import pytest
from transformers import Qwen2MoeConfig, Qwen3MoeConfig

from verl.utils.flops_counter import FlopsCounter


@pytest.mark.parametrize(
    "config_cls, extra_args, mlp_weights",
    [
        # Routed experts and router: 2 * 3 * 8 * 3 + 8 * 4 = 176 weights per token.
        (Qwen3MoeConfig, {"head_dim": 4}, 4 * 176),
        # Qwen2 also uses the shared MLP (3 * 8 * 5) and its scalar gate (8).
        (Qwen2MoeConfig, {"shared_expert_intermediate_size": 5}, 4 * (176 + 120 + 8)),
        # With stride two, layers 1 and 3 are candidates, but layer 1 is dense.
        (Qwen3MoeConfig, {"head_dim": 4, "decoder_sparse_step": 2, "mlp_only_layers": [1]}, 176 + 3 * 288),
    ],
)
def test_qwen_moe_active_mlp_weights(config_cls, extra_args, mlp_weights):
    config = config_cls(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=12,
        moe_intermediate_size=3,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_experts=4,
        num_experts_per_tok=2,
        **extra_args,
    )
    with patch("verl.utils.flops_counter.get_device_flops", return_value=0):
        achieved, _ = FlopsCounter(config).estimate_flops([2, 3], delta_time=1.0)

    # Identical attention projections, embedding, output head and attention products in all cases.
    other_weights = 4 * 8 * (8 + 4 + 4 + 8) + 2 * 32 * 8
    attention_flops = 12 * (2**2 + 3**2) * 8 * 4
    assert achieved * 1e12 == pytest.approx(6 * 5 * (mlp_weights + other_weights) + attention_flops)
