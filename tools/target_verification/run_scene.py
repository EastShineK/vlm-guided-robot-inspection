"""Own the Isaac Sim camera and Nav2 processes for a verification run."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rgbd_capture.rgbd_capture_job import (
    CONFIG, HERE as CAPTURE_TOOLS, ISAAC, Job, NAV_CONFIG, active_processes,
)
from rgbd_capture.rgbd_dataset_writer import atomic_json


def run(session, *, fixture=None, episode=None, episode_timeout=600, nav_config=NAV_CONFIG, camera_overrides=None):
    if {"kit.exe", "component_container_isolated.exe"} & active_processes():
        raise RuntimeError("An Isaac Sim or Nav2 session already exists")
    job = Job(session)
    status = "failed"
    detail = ""
    try:
        os.environ.update(VRI_RGBD_CAPTURE_SESSION=str(session), ROS_LOG_DIR=str(session / "ros_logs"),
                          RMW_IMPLEMENTATION="rmw_zenoh_cpp", ROS_DOMAIN_ID="0", PYTHONUNBUFFERED="1")
        if fixture:
            os.environ["VRI_WAREHOUSE_FIXTURE"] = str(fixture)
        (session / "ros_logs").mkdir()
        camera = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["camera"]
        if camera_overrides is not None:
            camera.update(camera_overrides)
        atomic_json(session / "camera_config.json", camera)
        params = session / "nav2_params.yaml"
        shutil.copyfile(nav_config, params)
        if "rmw_zenohd.exe" not in active_processes():
            router = job.start("zenoh", ["ros2", "run", "rmw_zenoh_cpp", "rmw_zenohd"])
            deadline = time.monotonic() + 50
            while "rmw_zenohd.exe" not in active_processes():
                if router.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("Zenoh startup failed")
                time.sleep(1)
        job.phase = "opening warehouse and RGB camera"
        job.status("running")
        sim = job.start("isaac", ["cmd.exe", "/d", "/c", "call", ISAAC,
                                "--/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge",
                                "--exec", (CAPTURE_TOOLS / "warehouse_rgbd_camera.py").as_posix()])
        deadline = time.monotonic() + 480
        while not (session / "scene_ready.json").is_file():
            if sim.poll() is not None or (session / "scene_error.txt").is_file() or time.monotonic() >= deadline:
                raise RuntimeError("Isaac scene startup failed; see scene_error.txt and isaac logs")
            time.sleep(2)
        job.phase = "starting Nav2"
        job.status("running")
        nav = job.start("nav2", ["ros2", "launch", "carter_navigation", "carter_navigation.launch.py",
                               f"params_file:={params.as_posix()}"])
        instruction = session / "episode_request.json"
        deadline = time.monotonic() + 45 * 60
        job.phase = "waiting for verification episode"
        job.status("scene_ready")
        while not instruction.is_file():
            if sim.poll() is not None or nav.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("Isaac Sim or Nav2 exited, or the episode launch window expired")
            time.sleep(1)
        job.phase = "running navigation and live verification"
        job.status("running")
        episode = episode or Path(__file__).with_name("run_episode.py")
        job.wait("episode", [sys.executable, "-u", episode, "--session", session], episode_timeout)
        result = json.loads((session / "episode_result.json").read_text(encoding="utf-8"))
        if result["state"] != "passed":
            raise RuntimeError(f"Episode ended with {result['state']}")
        status, detail = "passed", str(session / "episode_result.json")
    except Exception:
        detail = traceback.format_exc()
        (session / "scene_job_error.txt").write_text(detail, encoding="utf-8")
    finally:
        try:
            job.close()
        except Exception:
            (session / "cleanup_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        job.phase = "episode complete" if status == "passed" else "scene or episode failed"
        job.status(status, detail)
    return 0 if status == "passed" else 1


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("session", type=Path)
    args = cli.parse_args()
    session = args.session.resolve()
    if session.parent != (ROOT / "local_runs/target_verification").resolve() or (session / "STATUS.json").exists():
        cli.error("Use a new session under local_runs/target_verification")
    sys.exit(run(session))


if __name__ == "__main__":
    main()
