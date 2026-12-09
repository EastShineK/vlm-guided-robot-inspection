"""Start one isolated Isaac Sim and Nav2 session."""

import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from server.inspection_evaluation.protocol import EPISODE_TIMEOUT_SEC
from tools.rgbd_capture.rgbd_capture_job import NAV_CONFIG
from tools.target_verification.run_scene import run


def configure_navigation(session):
    public = json.loads((session / "episode_request.json").read_text(encoding="utf-8"))["trial"]["public"]
    x, y, yaw = public["initial_world_pose"]
    # The supplied warehouse occupancy map is registered to the USD floor axes.
    parameters = yaml.safe_load(NAV_CONFIG.read_text(encoding="utf-8"))
    amcl = parameters["amcl"]["ros__parameters"]
    amcl["initial_pose"].update(x=x, y=y, yaw=yaw)
    output = session / "frozen_start_nav2.yaml"
    output.write_text(yaml.safe_dump(parameters, sort_keys=False), encoding="utf-8")
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("session", type=Path)
    options = cli.parse_args()
    here = Path(__file__).resolve().parent
    sys.exit(run(options.session, fixture=here / "warehouse_fixture.py", episode=here / "episode.py",
                 episode_timeout=EPISODE_TIMEOUT_SEC, nav_config=configure_navigation(options.session)))
