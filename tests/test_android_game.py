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
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image


@pytest.mark.parametrize(
    "attempts, score_text, expected_score",
    [
        ([False] * 20, "100", None),
        ([True] * 7 + [False] * 13, "170", None),
        ([False, True] * 10, "200", 200),
        ([True] * 10, "0", 0),
        ([True] * 10, "unknown", None),
    ],
)
def test_final_score_requires_all_rounds(tmp_path, monkeypatch, attempts, score_text, expected_score):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples" / "android_gui_cookbook"))
    import play_agent

    controller = Mock()
    controller.get_screen_resolution.return_value = (720, 1280)
    controller.capture_screenshot.return_value = Image.new("RGB", (1, 1))
    monkeypatch.setattr(play_agent, "ADBController", Mock(return_value=controller))
    monkeypatch.setattr(play_agent.time, "sleep", lambda _: None)
    client = Mock(model_type="ollama", model_name="test")
    client.query.return_value = score_text
    agent = play_agent.GameAgent("test", client, str(tmp_path))
    monkeypatch.setattr(agent, "play_one_round", Mock(side_effect=attempts))

    result = agent.run_game()

    assert result["final_score"] == expected_score
    assert result["total_rounds"] == 10
    assert result["completed_rounds"] == sum(attempts)
    assert client.query.call_count == int(sum(attempts) == 10)
    assert list(agent.screenshot_dir.glob("final_score_*.png"))
    saved = next(agent.screenshot_dir.glob("result_*.json"))
    assert json.loads(saved.read_text(encoding="utf-8")) == result
