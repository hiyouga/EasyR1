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

import importlib.util
import os

import pytest


_R1V_PATH = os.path.join(os.path.dirname(__file__), "..", "examples", "reward_function", "r1v.py")
_spec = importlib.util.spec_from_file_location("r1v_reward", _R1V_PATH)
r1v = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r1v)


@pytest.mark.parametrize(
    "response",
    [
        "<think>count the objects</think><answer>3</answer>",
        "<think>count the objects</think>\n<answer>\n3\n</answer>",
        "<think>count the objects</think>\n<answer>\n  3\n</answer>",
    ],
)
def test_r1v_accepts_correct_answer_across_lines(response):
    score = r1v.compute_score({"response": response, "ground_truth": "3"})
    assert score == {"overall": 1.0, "format": 1.0, "accuracy": 1.0}


def test_r1v_rejects_wrong_answer_across_lines():
    score = r1v.compute_score({"response": "<think>count</think>\n<answer>\n4\n</answer>", "ground_truth": "3"})
    assert score["accuracy"] == 0.0
