"""Capture matched RGB-D visits before and after blind warehouse changes."""

import argparse
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from server.inspection_evaluation.protocol import non_floor_contacts
from server.target_verification.protocol import write_json
from tools.active_reobservation.warehouse_suite import RgbdObserver
from tools.inspection_evaluation.episode import Episode
from tools.target_verification.run_episode import read, until

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rgbd_capture.rgbd_capture_node import preflight


def survey(session, setup):
    executor = observer = None
    started = time.monotonic()
    try:
        rclpy.init(args=[])
        preflight(session / "navigation_health.json")
        observer = RgbdObserver(read(session / "camera_config.json"))
        executor = SingleThreadedExecutor()
        executor.add_node(observer)
        policy = read(ROOT / "configs/active_reobservation/warehouse_scenarios.json")["policy"]
        config = {"public": {"id": "warehouse_change", "category": "twin_update", "split": "evaluation"},
                  "method": "usd_oracle", "policy": policy}
        robot = Episode(session, config, {}, observer, executor)
        baseline = robot.fixture("contacts")["contacts"]
        alignment, transform = robot.align()
        write_json(session / "map_alignment.json", alignment)
        cases = ("reference", "a", "b", "c", "d")
        navigation, index = [], []
        for view, (x, y, yaw) in enumerate(setup["viewpoints"]):
            robot.progress("moving to the next survey viewpoint", view=view)
            if view:
                robot.fixture("expose", case="reference", view=view)
                goal_x, goal_y = transform.xy_to_map(x, y)
                goal = {"frame_id": "map", "x_m": goal_x, "y_m": goal_y, "yaw_rad": yaw - transform.yaw_rad}
                plan = robot.planner.compute(goal)
                write_json(session / f"view_{view:02}_plan.json", plan)
                if plan["status"] != "reachable":
                    raise RuntimeError(f"Survey viewpoint {view} lacks a Nav2 path")
                response = robot.drive(goal)
                navigation.append(response)
                write_json(session / "navigation.json", navigation)
                if response["status"] != "succeeded":
                    raise RuntimeError(f"Survey navigation {view} was {response['status']}")
            for case in cases:
                robot.progress("capturing matched robot RGB-D", view=view, exposure=case)
                robot.fixture("expose", case=case, view=view)
                # Use advancing simulation time so a pre-intervention rendered frame cannot be selected.
                after = observer.clock_ns + 1_000_000_000
                until(executor, lambda: observer.clock_ns >= after, 15, "Simulator did not settle after the exposure")
                location = session / "captures" / f"view_{view:02}" / case
                location.mkdir(parents=True)
                for image in range(setup["samples_per_visit"]):
                    sample = location / f"frame_{image:02}"
                    robot.capture_rgbd(sample)
                    index.append({"view": view, "exposure": case, "frame": image,
                                  "path": str(sample.relative_to(session)).replace("\\", "/"),
                                  "holdout": view == setup["holdout_index"]})
        ending = robot.fixture("contacts")["contacts"]
        contacts = {key: count - baseline.get(key, 0) for key, count in ending.items() if count > baseline.get(key, 0)}
        non_floor = non_floor_contacts(contacts, read(session / "floor_markings.json"))
        write_json(session / "survey_index.json", {"frames": index, "coordinate_frame": "Isaac Sim world",
                                                  "depth_unit": "m", "depth_convention": "optical z"})
        write_json(session / "episode_result.json", {"state": "passed" if not non_floor else "failed",
                   "frames": len(index), "views": len(setup["viewpoints"]), "contact_by_object": non_floor,
                   "raw_contact_by_object": contacts, "survey_seconds": time.monotonic() - started,
                   "navigation_path_m": sum(row["feedback_path_length_m"] for row in navigation)})
        return 0 if not non_floor else 1
    except Exception:
        (session / "episode_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return 1
    finally:
        if executor:
            if observer:
                executor.remove_node(observer)
                observer.destroy_node()
            executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--session", type=Path, required=True)
    cli.add_argument("--launch", action="store_true")
    cli.add_argument("--setup", type=Path)
    options = cli.parse_args()
    session = options.session.resolve()
    if options.launch:
        from tools.inspection_evaluation.run_trial import configure_navigation
        from tools.target_verification.run_scene import run

        setup = read(options.setup or ROOT / "configs/twin_update/warehouse_survey.json")
        write_json(session / "setup.json", setup)
        write_json(session / "episode_request.json", {"trial": {"public": {"initial_world_pose": setup["viewpoints"][0]}}})
        sys.exit(run(session, fixture=Path(__file__).with_name("warehouse_fixture.py"), episode=Path(__file__),
                     episode_timeout=1900, nav_config=configure_navigation(session)))
    sys.exit(survey(session, read(session / "setup.json")))
