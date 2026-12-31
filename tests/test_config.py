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

from pathlib import Path

import pytest
from omegaconf import OmegaConf

from verl.trainer.config import DataConfig, PPOConfig
from verl.utils.py_functional import get_abs_path
from verl.workers.actor.config import ActorConfig
from verl.workers.reward.config import RewardConfig


def test_get_abs_path_validates_paths(tmp_path):
    assert get_abs_path(None) is None

    existing = tmp_path / "exists.txt"
    existing.write_text("test", encoding="utf-8")
    assert get_abs_path(str(existing)) == str(existing.resolve())

    with pytest.raises(FileNotFoundError, match="not found"):
        get_abs_path(str(tmp_path / "missing.txt"))


def test_ppo_config_schema_and_example_yaml():
    config = OmegaConf.structured(PPOConfig())
    assert list(config.trainer.logger) == ["console", "wandb"]

    example_config_path = Path(__file__).parents[1] / "examples" / "config.yaml"
    merged = OmegaConf.merge(config, OmegaConf.load(example_config_path))
    obj = OmegaConf.to_object(merged)
    obj.deep_post_init()
    assert obj.trainer.logger == ("file", "wandb")


def test_data_config_validates_pixels_and_missing_files(tmp_path):
    with pytest.raises(ValueError, match="min_pixels"):
        DataConfig(train_files="dummy", min_pixels=100, max_pixels=10).post_init()

    with pytest.raises(FileNotFoundError):
        DataConfig(train_files="dummy", format_prompt=str(tmp_path / "missing.jinja")).post_init()


def test_reward_config_missing_file_raises(tmp_path):
    config = RewardConfig(reward_function=f"{tmp_path / 'missing.py'}:compute_score")
    with pytest.raises(FileNotFoundError):
        config.post_init()


def test_actor_config_validation():
    ActorConfig().post_init()

    with pytest.raises(ValueError, match="loss_type"):
        ActorConfig(loss_type="unknown").post_init()

    with pytest.raises(ValueError, match="loss_avg_mode"):
        ActorConfig(loss_avg_mode="unknown").post_init()

    with pytest.raises(ValueError, match="tau_positive"):
        ActorConfig(tau_positive=0.0).post_init()

    with pytest.raises(ValueError, match="tau_positive"):
        ActorConfig(tau_negative=-1.0).post_init()


def test_deep_post_init_validates_actor_config():
    config = OmegaConf.merge(
        OmegaConf.structured(PPOConfig()),
        OmegaConf.create({"worker": {"actor": {"loss_type": "unknown"}}}),
    )
    obj = OmegaConf.to_object(config)
    with pytest.raises(ValueError, match="loss_type"):
        obj.deep_post_init()
