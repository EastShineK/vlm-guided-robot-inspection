"""Collect sequential RGB-D changes only after successful Nav2 arrivals."""

import argparse
from collections import Counter
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rgbd_capture.rgbd_capture_node import preflight

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from server.inspection_evaluation.protocol import non_floor_contacts
from server.target_verification.protocol import write_json
from tools.active_reobservation.warehouse_suite import RgbdObserver
from tools.inspection_evaluation.episode import Episode
from tools.target_verification.run_episode import read, until


CASES = tuple(f"capture{i}" for i in range(5))


def collect_view(robot, session, attempt, view, cases=CASES):
    cameras, depths, raw = [], [], []
    parent = session / "captures" / f"attempt_{attempt:02}"
    parent.mkdir(parents=True)
    for case in cases:
        robot.progress("capturing synchronized RGB-D after Nav2 arrival", view=view, attempted_goal=attempt, exposure=case)
        robot.fixture("expose", case=case, view=view)
        after = robot.observer.clock_ns + 1_000_000_000
        until(robot.executor, lambda: robot.observer.clock_ns >= after, 20, "Simulator did not settle after exposure")
        path, _, depth, pose, metadata = robot.capture_rgbd(parent / case)
        depths.append(depth)
        cameras.append(pose)
        raw.append((path, metadata))
    if len(cases) == 1:
        depth = depths[0]
        if np.count_nonzero((depth > .12) & (depth < 24.)) < 10000:
            return None, "background observation lacks metric depth support"
        return raw, None
    if max(np.linalg.norm(pose[:3, 3] - cameras[0][:3, 3]) for pose in cameras) > .035:
        return None, "camera translated while the robot was stopped"
    if min(np.trace(pose[:3, :3].T @ cameras[0][:3, :3]) for pose in cameras) < 1 + 2 * np.cos(.035):
        return None, "camera rotated while the robot was stopped"
    with np.errstate(invalid="ignore"):
        first, added, removed = depths[:3]
        visible = (first > .12) & (first < 24.) & (added > .12) & (added < 24.) & (removed > .12) & (removed < 24.)
        support = visible & ((first - added) > .08) & ((removed - added) > .08)
    if support.sum() < 300:
        return None, "no usable paired depth change at the arrived camera pose"
    return raw, None


def register(session, raw, index, split, cases=CASES):
    records = []
    for case, (source, metadata) in zip(cases, raw):
        if not metadata["rgb_timestamp_ns"] == metadata["depth_timestamp_ns"] > metadata["request_timestamp_ns"]:
            raise ValueError("RGB and depth must be synchronized and fresh")
        spec = metadata["intrinsics"]
        k = spec["K_row_major"]
        intrinsics = {"width": spec["width"], "height": spec["height"], "fx": k[0], "fy": k[4], "cx": k[2], "cy": k[5]}
        name = f"trial00_{index:03}_{case}"
        target = session / "sensor/frames" / name
        target.mkdir(parents=True)
        os.link(source / "live_rgb.png", target / "rgb.png")
        os.link(source / "depth.npy", target / "depth.npy")
        records.append({"id": name, "case": case, "zone": "trial00", "split": split, "view": index,
                        "intrinsics": intrinsics, "T_world_camera": metadata["T_world_camera"],
                        "timestamp_ns": metadata["rgb_timestamp_ns"], "source": source.relative_to(session).as_posix()})
    return records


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
        robot = Episode(session, {"public": {"id": "driven_twin_survey", "split": "evaluation",
                        "category": "twin_update"}, "method": "usd_oracle", "policy": policy}, {}, observer, executor)
        contacts_at_start = Counter(robot.fixture("contacts")["contacts"])
        floor_markings = read(session / "floor_markings.json")

        def contact_delta():
            return non_floor_contacts(Counter(robot.fixture("contacts")["contacts"]) - contacts_at_start, floor_markings)

        alignment, transform = robot.align()
        write_json(session / "map_alignment.json", alignment)
        navigation, records, visited = [], [], []
        excluded = [np.asarray(point) for point in setup.get("excluded_camera_positions", [])]
        attempt = 0
        captured_splits = Counter()
        contact_checks = setup.get("stop_on_contact", False)
        non_floor = {}
        for index, visit in enumerate(setup["visits"]):
            cases = ("capture0",) if visit.get("background_only") else CASES
            if setup.get("stop_after_minimum") and captured_splits[visit["split"]] >= setup["minimum_views"][visit["split"]]:
                continue
            for x, y, yaw in visit["goals"]:
                attempt += 1
                robot.fixture("expose", case="capture0", view=index)
                goal_x, goal_y = transform.xy_to_map(x, y)
                goal = {"frame_id": "map", "x_m": goal_x, "y_m": goal_y, "yaw_rad": yaw - transform.yaw_rad}
                robot.progress("driving to the next survey viewpoint", view=index, split=visit["split"], attempted_goal=attempt)
                plan = robot.planner.compute(goal)
                write_json(session / f"plan_{attempt:02}.json", plan)
                step = {"attempt": attempt, "view": index, "split": visit["split"], "target_pose": goal,
                        "background_only": len(cases) == 1}
                if plan["status"] != "reachable":
                    navigation.append({**step, "status": "unreachable"})
                    write_json(session / "navigation.json", navigation)
                    continue
                step.update(robot.drive(goal, timeout=setup.get("navigation_timeout_sec", 115.0)))
                if contact_checks:
                    non_floor = step["contacts_after_drive"] = contact_delta()
                navigation.append(step)
                write_json(session / "navigation.json", navigation)
                if non_floor:
                    break
                if step["status"] != "succeeded" or step["feedback_path_length_m"] < .10:
                    continue
                raw, issue = collect_view(robot, session, attempt, index, cases)
                if contact_checks:
                    non_floor = step["contacts_after_capture"] = contact_delta()
                    if non_floor:
                        issue = "non-floor contact during RGB-D capture"
                if issue is None:
                    camera = np.asarray(raw[0][1]["T_world_camera"])[:3, 3]
                    if any(np.linalg.norm(camera - prior) < .21 for prior in (*visited, *excluded)):
                        issue = "arrived camera too close to an accepted survey location"
                step["sensor_issue"] = issue
                step["accepted_for_survey"] = issue is None
                write_json(session / "navigation.json", navigation)
                if issue is None:
                    visited.append(camera)
                    records.extend(register(session, raw, index, visit["split"], cases))
                    captured_splits[visit["split"]] += 1
                    write_json(session / "sensor/sensor_manifest.json", {"frames": records, "coordinate_frame": "Isaac Sim world",
                               "length_unit": "m", "depth_convention": "optical z", "pose_source": "live_camera_tf_after_nav2"})
                    break
                if non_floor:
                    break
            else:
                if "minimum_views" not in setup:
                    raise RuntimeError(f"No successful distinct Nav2 arrival with RGB-D support at visit {index}")
                robot.progress("recording an unavailable candidate and continuing", view=index, split=visit["split"])
            if non_floor:
                break
        required = setup.get("minimum_views", {})
        robot.fixture("expose", case="capture0", view=len(visited) - 1)
        non_floor = contact_delta()
        missing = {split: count - captured_splits[split] for split, count in required.items() if captured_splits[split] < count}
        result = {"state": "passed" if not non_floor and not missing else "failed", "frames": len(records), "views": len(visited),
                  "training_views": captured_splits["train"], "validation_views": captured_splits["validation"],
                  "evaluation_views": captured_splits["test"],
                  "contact_by_object": non_floor, "missing_views": missing, "seconds": time.monotonic() - started,
                  "navigation_path_m": sum(step.get("feedback_path_length_m", 0.) for step in navigation)}
        write_json(session / "episode_result.json", result)
        return 0 if not non_floor and not missing else 1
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
    cli.add_argument("--quality", action="store_true")
    cli.add_argument("--setup", type=Path)
    args = cli.parse_args()
    session = args.session.resolve()
    if args.launch:
        from tools.inspection_evaluation.run_trial import configure_navigation
        from tools.target_verification.run_scene import run

        config = "driven_warehouse_quality_survey.json" if args.quality else "driven_warehouse_survey.json"
        setup = read(args.setup or ROOT / "configs/twin_update" / config)
        write_json(session / "setup.json", setup)
        write_json(session / "episode_request.json", {"trial": {"public": {"initial_world_pose": setup["initial_world_pose"]}}})
        sys.exit(run(session, fixture=Path(__file__).with_name("warehouse_fixture.py"), episode=Path(__file__),
                     episode_timeout=3800 if args.quality else 2300,
                     nav_config=configure_navigation(session), camera_overrides=setup["camera"]))
    sys.exit(survey(session, read(session / "setup.json")))
