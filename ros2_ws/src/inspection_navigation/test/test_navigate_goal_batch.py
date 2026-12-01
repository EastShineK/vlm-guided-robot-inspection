import json

import pytest

from inspection_navigation.navigate_goal_batch import load_goals


def test_load_goals_normalizes_values(tmp_path):
    path = tmp_path / "goals.json"
    path.write_text(
        json.dumps([{"run_id": "trial_a", "x": 1, "y": "2.5", "yaw": 0}]),
        encoding="utf-8",
    )

    assert load_goals(path) == [
        {"run_id": "trial_a", "x": 1.0, "y": 2.5, "yaw": 0.0}
    ]


@pytest.mark.parametrize("payload", [[], {}, [{"x": 1, "y": 2}]])
def test_load_goals_rejects_invalid_payload(tmp_path, payload):
    path = tmp_path / "goals.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        load_goals(path)
