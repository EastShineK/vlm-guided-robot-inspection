import json
import math

import pytest

from inspection_navigation.navigate_to_pose_client import (
    quaternion_to_yaw,
    yaw_to_quaternion,
)
from inspection_navigation.result_writer import write_result


@pytest.mark.parametrize("yaw", [-math.pi, -0.75, 0.0, 1.25, math.pi])
def test_yaw_quaternion_round_trip(yaw: float) -> None:
    quaternion = yaw_to_quaternion(yaw)
    recovered = quaternion_to_yaw(quaternion["z"], quaternion["w"])

    assert math.sin(recovered) == pytest.approx(math.sin(yaw))
    assert math.cos(recovered) == pytest.approx(math.cos(yaw))
    assert quaternion["z"] ** 2 + quaternion["w"] ** 2 == pytest.approx(1.0)


def test_result_writer_creates_valid_json(tmp_path) -> None:
    output = tmp_path / "nested" / "result.json"

    write_result(output, {"status": "succeeded", "value": None})

    assert json.loads(output.read_text(encoding="utf-8")) == {
        "status": "succeeded",
        "value": None,
    }
