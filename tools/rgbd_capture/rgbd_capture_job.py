"""Own the local Isaac Sim/ROS survey, validation and terminal status."""

import argparse
import csv
from datetime import datetime
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import yaml

from rgbd_capture.rgbd_dataset_writer import atomic_json


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORKSPACE = Path(os.environ.get("VRI_ROS_WORKSPACE") or ROOT.parent / "isrws/jazzy_ws").resolve()
ISAAC = Path(os.environ.get("VRI_ISAAC_SIM_BAT") or ROOT.parent / "IsaacSim/isaac-sim.bat").resolve()
CONFIG = ROOT / "configs/capture/warehouse_rgbd_capture.yaml"
NAV_CONFIG = ROOT / "configs/nav2/carter_replanning.yaml"


def active_processes():
    listing = subprocess.check_output(["tasklist", "/FO", "CSV", "/NH"],
                                      text=True, errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
    return {row[0].lower() for row in csv.reader(listing) if row}


class Job:
    def __init__(self, session):
        self.session = session
        self.children = []
        self.phase = "startup"
        self.status("running")

    def status(self, state, detail=""):
        payload = dict(state=state, phase=self.phase, detail=detail, worker_pid=os.getpid(),
                       session=str(self.session), updated_at=datetime.now().astimezone().isoformat())
        for attempt in range(10):
            try:
                atomic_json(self.session / "STATUS.json", payload)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.1)

    def start(self, name, args):
        with (self.session / f"{name}.out.log").open("wb") as out:
            with (self.session / f"{name}.err.log").open("wb") as err:
                process = subprocess.Popen([str(arg) for arg in args], cwd=WORKSPACE, stdout=out, stderr=err,
                                           creationflags=subprocess.CREATE_NO_WINDOW)
        self.children.append((name, process))
        return process

    def wait(self, name, args, timeout):
        process = self.start(name, args)
        try:
            code = process.wait(timeout)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError(f"{name} timed out. Check {name}.err.log") from error
        if code != 0:
            raise RuntimeError(f"{name} exited with code {code}. Check {name}.err.log and {name}.out.log")

    def collect(self, *, camera_size=None, survey_only=False):
        if {"kit.exe", "component_container_isolated.exe"} & active_processes():
            raise RuntimeError("Another Isaac Sim or Nav2 session is already running")
        os.environ["VRI_RGBD_CAPTURE_SESSION"] = str(self.session)
        os.environ["ROS_LOG_DIR"] = str(self.session / "ros_logs")
        os.environ["RMW_IMPLEMENTATION"] = "rmw_zenoh_cpp"
        os.environ["ROS_DOMAIN_ID"] = "0"
        os.environ["PYTHONUNBUFFERED"] = "1"
        (self.session / "ros_logs").mkdir()
        snapshot = self.session / "config.yaml"
        shutil.copyfile(CONFIG, snapshot)
        config = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
        if camera_size:
            config["camera"].update(width=camera_size[0], height=camera_size[1])
            snapshot.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        params = self.session / "nav2_params.yaml"
        shutil.copyfile(NAV_CONFIG, params)
        camera = config["camera"]
        atomic_json(self.session / "camera_config.json", camera)
        if "rmw_zenohd.exe" not in active_processes():
            router = self.start("zenoh", ["ros2", "run", "rmw_zenoh_cpp", "rmw_zenohd"])
            until = time.monotonic() + 50
            while "rmw_zenohd.exe" not in active_processes():
                if router.poll() is not None or time.monotonic() >= until:
                    raise RuntimeError("Zenoh failed to start. See zenoh.err.log")
                time.sleep(1)
        self.phase = "opening warehouse"
        self.status("running")
        sim = self.start("isaac", ["cmd.exe", "/d", "/c", "call", ISAAC,
                                  "--/isaac/startup/ros_bridge_extension=isaacsim.ros2.bridge",
                                  "--exec", (HERE / "warehouse_rgbd_camera.py").as_posix()])
        scene = self.session / "scene_ready.json"
        until = time.monotonic() + 480
        while not scene.is_file():
            if sim.poll() is not None or (self.session / "scene_error.txt").exists() or time.monotonic() >= until:
                raise RuntimeError("Camera scene did not start. See isaac.out.log and scene_error.txt")
            time.sleep(2)
        self.start("nav2", ["ros2", "launch", "carter_navigation", "carter_navigation.launch.py",
                           f"params_file:={params.as_posix()}"])
        output = ROOT / "data/captures" / ("map_capture_" + self.session.name.removeprefix("run_"))
        atomic_json(self.session / "datasets.json", {
            "smoke": str(output / "smoke"), "survey": str(output / "survey"),
        })
        for mode in (("survey",) if survey_only else ("smoke", "survey")):
            target = output / mode
            self.phase = f"collecting {mode}"
            self.status("running")
            self.wait(mode, [sys.executable, "-m", "rgbd_capture.rgbd_capture_node", "--config", snapshot,
                             "--scene-metadata", scene, "--output-dir", target, "--mode", mode], 2100)
            self.phase = f"validating {mode}"
            self.status("running")
            self.wait(f"{mode}_validation", [sys.executable, "-m", "rgbd_capture.validate_rgbd_dataset", target], 900)
        self.phase = "local capture complete"
        return f"{output / 'survey'}; visual review and server verification pending"

    def close(self):
        for name, process in reversed(self.children):
            if process.poll() is not None:
                continue
            if name == "isaac" and (self.session / "scene_ready.json").exists():
                (self.session / "quit.request").touch()
                try:
                    process.wait(18)
                    continue
                except subprocess.TimeoutExpired:
                    pass
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], check=False,
                           capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            process.wait(12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--camera-size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--survey-only", action="store_true")
    args = parser.parse_args()
    if args.camera_size and min(args.camera_size) < 1:
        parser.error("Camera dimensions must be positive")
    root = ROOT / "local_runs/rgbd_capture"
    session = args.session.resolve()
    if session.parent != root.resolve() or (session / "STATUS.json").exists():
        parser.error("Expected a new run under local_runs/rgbd_capture")
    lock = root / "capture.lock"
    with lock.open("a+b") as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        job = Job(session)
        state = "failed"
        try:
            detail = job.collect(camera_size=args.camera_size, survey_only=args.survey_only)
            state = "local_ready"
        except Exception as error:
            traceback.print_exc()
            detail = str(error)
        finally:
            try:
                job.close()
            except Exception:
                traceback.print_exc()
            job.status(state, detail)
    return 0 if state == "local_ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
