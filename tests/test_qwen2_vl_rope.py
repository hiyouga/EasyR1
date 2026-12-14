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

from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLModel
from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLModel

from verl.models.transformers.qwen2_vl import get_rope_index


IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, VISION_START_TOKEN_ID, VISION_END_TOKEN_ID = 151655, 151656, 151652, 151653
TOKEN_IDS = {
    "<|image_pad|>": IMAGE_TOKEN_ID,
    "<|video_pad|>": VIDEO_TOKEN_ID,
    "<|vision_start|>": VISION_START_TOKEN_ID,
}
MODEL_CONFIG = SimpleNamespace(
    vision_config=SimpleNamespace(spatial_merge_size=2, tokens_per_second=2),
    image_token_id=IMAGE_TOKEN_ID,
    video_token_id=VIDEO_TOKEN_ID,
    vision_start_token_id=VISION_START_TOKEN_ID,
)


def _make_processor(model_input_names: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        image_processor=SimpleNamespace(merge_size=2),
        tokenizer=SimpleNamespace(convert_tokens_to_ids=TOKEN_IDS.get),
        model_input_names=model_input_names,
    )


def _make_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # left padding, an image with a 1x2x2 merged grid, then a video with a 3x2x2 merged grid
    image_grid_thw = torch.tensor([[1, 4, 4]])
    video_grid_thw = torch.tensor([[3, 4, 4]])
    input_ids = torch.tensor(
        [0, 0, 1, 2, VISION_START_TOKEN_ID]
        + [IMAGE_TOKEN_ID] * 4
        + [VISION_END_TOKEN_ID, 3, VISION_START_TOKEN_ID]
        + [VIDEO_TOKEN_ID] * 12
        + [VISION_END_TOKEN_ID, 4, 5]
    )
    attention_mask = torch.ones_like(input_ids)
    attention_mask[:2] = 0
    return input_ids, attention_mask, image_grid_thw, video_grid_thw


def test_qwen2_vl_video_rope_index_matches_transformers():
    input_ids, attention_mask, image_grid_thw, video_grid_thw = _make_inputs()
    processor = _make_processor(["input_ids", "attention_mask", "pixel_values", "image_grid_thw"])
    expected, _ = Qwen2VLModel.get_rope_index(
        SimpleNamespace(config=MODEL_CONFIG), input_ids[None], image_grid_thw, video_grid_thw, attention_mask[None]
    )
    position_ids = get_rope_index(
        processor,
        input_ids=input_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        attention_mask=attention_mask,
    )
    torch.testing.assert_close(position_ids, expected[:, 0])


@pytest.mark.parametrize("second_per_grid_t", [1.0, 2.0])
def test_qwen2_5_vl_video_rope_index_matches_transformers(second_per_grid_t: float):
    input_ids, attention_mask, image_grid_thw, video_grid_thw = _make_inputs()
    processor = _make_processor(
        ["input_ids", "attention_mask", "pixel_values", "image_grid_thw", "second_per_grid_ts"]
    )
    expected, _ = Qwen2_5_VLModel.get_rope_index(
        SimpleNamespace(config=MODEL_CONFIG),
        input_ids[None],
        image_grid_thw,
        video_grid_thw,
        torch.tensor([second_per_grid_t]),
        attention_mask[None],
    )
    position_ids = get_rope_index(
        processor,
        input_ids=input_ids,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        second_per_grid_ts=[second_per_grid_t],
        attention_mask=attention_mask,
    )
    torch.testing.assert_close(position_ids, expected[:, 0])
