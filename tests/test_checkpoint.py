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


import json
import os
import shutil
import uuid

import pytest

from verl.utils.checkpoint import (
    CHECKPOINT_TRACKER,
    find_latest_ckpt,
    is_best_ckpt,
    load_checkpoint_tracker,
    remove_obsolete_ckpt,
)


@pytest.fixture
def save_checkpoint_path():
    ckpt_dir = os.path.join("checkpoints", str(uuid.uuid4()))
    os.makedirs(ckpt_dir, exist_ok=True)
    yield ckpt_dir
    shutil.rmtree(ckpt_dir, ignore_errors=True)


def test_find_latest_ckpt(save_checkpoint_path):
    with open(os.path.join(save_checkpoint_path, CHECKPOINT_TRACKER), "w") as f:
        json.dump({"last_global_step": 10}, f, ensure_ascii=False, indent=2)

    assert find_latest_ckpt(save_checkpoint_path)[0] is None
    os.makedirs(os.path.join(save_checkpoint_path, "global_step_10"), exist_ok=True)
    assert find_latest_ckpt(save_checkpoint_path)[0] == os.path.join(save_checkpoint_path, "global_step_10")


def test_remove_obsolete_ckpt(save_checkpoint_path):
    for step in range(5, 30, 5):
        os.makedirs(os.path.join(save_checkpoint_path, f"global_step_{step}"), exist_ok=True)

    remove_obsolete_ckpt(save_checkpoint_path, global_step=30, best_global_step=10, save_limit=3)
    for step in range(5, 30, 5):
        is_exist = step in [10, 25]
        assert os.path.exists(os.path.join(save_checkpoint_path, f"global_step_{step}")) == is_exist


def test_load_checkpoint_tracker(save_checkpoint_path):
    assert load_checkpoint_tracker(save_checkpoint_path) is None
    tracker_info = {"best_global_step": 10, "best_val_reward_score": 0.6, "last_global_step": 20}
    with open(os.path.join(save_checkpoint_path, CHECKPOINT_TRACKER), "w") as f:
        json.dump(tracker_info, f)

    assert load_checkpoint_tracker(save_checkpoint_path) == tracker_info


def test_is_best_ckpt():
    # no validation has been run at all
    assert not is_best_ckpt(5, val_reward_score=None, val_reward_step=None, best_val_reward_score=None)
    # the score was computed before training (step 0) or at an earlier validation, not for these weights
    assert not is_best_ckpt(5, val_reward_score=0.2, val_reward_step=0, best_val_reward_score=None)
    assert not is_best_ckpt(15, val_reward_score=0.9, val_reward_step=10, best_val_reward_score=0.5)
    # the first validated checkpoint is the best one, whatever the reward scale is
    assert is_best_ckpt(10, val_reward_score=-1.5, val_reward_step=10, best_val_reward_score=None)
    assert is_best_ckpt(20, val_reward_score=0.6, val_reward_step=20, best_val_reward_score=0.5)
    assert not is_best_ckpt(20, val_reward_score=0.4, val_reward_step=20, best_val_reward_score=0.5)


def test_best_ckpt_kept_with_save_freq_unlike_val_freq(save_checkpoint_path):
    """save_freq=5, val_freq=10, save_limit=2: only steps 10 and 20 are validated."""
    val_scores = {0: 0.1, 10: 0.7, 20: 0.3}  # step 0 is the validation before training
    val_reward_score, val_reward_step = None, None
    best_val_reward_score, best_global_step = None, None
    for global_step in range(0, 35, 5):
        if global_step in val_scores:
            val_reward_score, val_reward_step = val_scores[global_step], global_step

        if global_step == 0:
            continue

        if is_best_ckpt(global_step, val_reward_score, val_reward_step, best_val_reward_score):
            best_val_reward_score, best_global_step = val_reward_score, global_step

        remove_obsolete_ckpt(save_checkpoint_path, global_step, best_global_step, save_limit=2)
        os.makedirs(os.path.join(save_checkpoint_path, f"global_step_{global_step}"), exist_ok=True)

    assert best_global_step == 10
    assert sorted(os.listdir(save_checkpoint_path)) == ["global_step_10", "global_step_30"]
