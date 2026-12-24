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

from examples.reward_function.dapo import accuracy_reward


def test_grouped_numbers():
    assert accuracy_reward("Answer: 1,234,567", "1234567") == 1.0
    assert accuracy_reward("Answer: -1,234", "-1234") == 1.0
    assert accuracy_reward("Answer: 1,234.50", "1234.50") == 1.0


def test_separate_numbers_are_not_joined():
    assert accuracy_reward("Answer: 1,2", "12") == -1.0
    assert accuracy_reward("Answer: 1,23,456", "123456") == -1.0
