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

import pytest
import torch
from PIL import Image

from verl.protocol import DataProto
from verl.utils.dataset import collate_fn, process_image


def test_collate_fn_preserves_equal_length_list_columns():
    features = [
        {"input_ids": torch.tensor([1, 2, 3]), "raw_prompt_ids": [1, 2, 3]},
        {"input_ids": torch.tensor([4, 5, 6]), "raw_prompt_ids": [7, 8, 9]},
    ]

    batch = collate_fn(features)
    assert batch["raw_prompt_ids"].shape == (2,)
    assert isinstance(batch["raw_prompt_ids"][0], list)
    assert batch["raw_prompt_ids"][0] == [1, 2, 3]
    assert batch["raw_prompt_ids"][1] == [7, 8, 9]


def test_dataproto_from_dict_preserves_equal_length_list_columns():
    data = DataProto.from_dict(non_tensors={"ids": [[1, 2], [3, 4]]})
    assert data.non_tensor_batch["ids"].shape == (2,)
    assert isinstance(data.non_tensor_batch["ids"][0], list)
    assert data.non_tensor_batch["ids"][0] == [1, 2]
    assert data.non_tensor_batch["ids"][1] == [3, 4]


@pytest.mark.parametrize("size", [(1000, 1), (1, 1000)])
def test_process_image_extreme_aspect_ratio_with_max_pixels(size):
    image = process_image(Image.new("RGB", size), min_pixels=None, max_pixels=100)
    assert image.width >= 1 and image.height >= 1
    assert image.width * image.height <= 100


def test_process_image_min_pixels_not_undershot():
    image = process_image(Image.new("RGB", (3, 5)), min_pixels=100, max_pixels=None)
    assert image.width * image.height >= 100


def test_process_image_rejects_invalid_pixel_bounds():
    with pytest.raises(ValueError, match="min_pixels"):
        process_image(Image.new("RGB", (10, 10)), min_pixels=1000, max_pixels=100)

    with pytest.raises(ValueError, match="min_pixels"):
        process_image(Image.new("RGB", (10, 10)), min_pixels=0, max_pixels=100)

    with pytest.raises(ValueError, match="max_pixels"):
        process_image(Image.new("RGB", (10, 10)), min_pixels=10, max_pixels=0)
