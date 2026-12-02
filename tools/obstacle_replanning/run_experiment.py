"""Run fixed-route baseline, pre-existing box and moving-robot box trials with live Nav2."""

import argparse
import json
import math
from pathlib import Path
import shutil
import time
import uuid

from geometry_msgs.msg import Twist
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener
import yaml

from inspection_navigation.diagnostic_bag import DiagnosticBagRecorder
from inspection_navigation.navigate_to_pose_client import NavigateToPoseClient
from inspection_navigation.navigation_health_check import NavigationHealthCheck, evaluate_health
from inspection_navigation.result_writer import write_result

from evidence import align_frames, crossing_offset, grid_counts, scan_hits, transform_xy


CONFIG = Path(__file__).resolve().parents[2] / "configs/scenes/warehouse_obstacles.yaml"
NAV_PARAMS = Path(__file__).resolve().parents[2] / "configs/nav2/carter_replanning.yaml"
TOPICS = (
    "/clock", "/tf", "/tf_static", "/chassis/odom", "/cmd_vel", "/plan", "/local_plan",
    "/scan",
    "/local_costmap/costmap", "/global_costmap/costmap",
)
DIAGNOSTIC_TOPICS = ("/cmd_vel_smoothed", "/collision_monitor_state")


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y*q.y + q.z*q.z))


class Measurements(Node):
    def __init__(self, config):
        super().__init__("inspection_replanning_measurements")
        self.start = config["start"]
        self.goal = config["goal"]
        self.center = config["box"]["map_xy"]
        self.size = config["box"]["size_xyz"]
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.latest = {}
        self.clock_ns = 0
        self.output = None
        self.tf_misses = {}
        self.phase = "setup"
        self.setup_velocity = self.create_publisher(Twist, "/cmd_vel", 10)
        for topic, msg_type, callback in (
            ("/clock", Clock, self.clock),
            ("/chassis/odom", Odometry, self.odom),
            ("/scan", LaserScan, self.scan),
            ("/local_costmap/costmap", OccupancyGrid, self.grid),
            ("/global_costmap/costmap", OccupancyGrid, self.grid),
            ("/plan", NavPath, self.path),
            ("/local_plan", NavPath, self.path),
        ):
            self.create_subscription(
                msg_type, topic, lambda msg, t=topic, cb=callback: cb(t, msg), qos_profile_sensor_data
            )
        self.clear_clients = [
            self.create_client(ClearEntireCostmap, f"/{side}_costmap/clear_entirely_{side}_costmap")
            for side in ("local", "global")
        ]

    def clock(self, topic, msg):
        self.clock_ns = stamp_ns(msg.clock)

    def transform(self, topic, header):
        if header.frame_id == "map":
            return (0, 0), (0, 0, 0, 1)
        try:
            tf = self.tf.lookup_transform("map", header.frame_id, Time.from_msg(header.stamp))
        except TransformException:
            try:
                tf = self.tf.lookup_transform("map", header.frame_id, Time())
            except TransformException:
                tf = None
            if tf is None or abs(stamp_ns(tf.header.stamp) - stamp_ns(header.stamp)) > 1_200_000_000:
                self.tf_misses[topic] = self.tf_misses.get(topic, 0) + 1
                return None
        p, q = tf.transform.translation, tf.transform.rotation
        return (p.x, p.y), (q.x, q.y, q.z, q.w)

    def pose(self):
        tf = self.tf.lookup_transform("map", "base_link", Time()).transform
        return [tf.translation.x, tf.translation.y, yaw(tf.rotation)]

    def record(self, topic, header, **fields):
        row = dict(topic=topic, phase=self.phase, sim_ns=stamp_ns(header.stamp),
                   wall_ns=time.time_ns(), **fields)
        self.latest[topic] = row
        if self.output:
            self.output.write(json.dumps(row, separators=(",", ":")) + "\n")

    def scan(self, topic, msg):
        frame = self.transform(topic, msg.header)
        if frame is not None:
            hits = scan_hits(msg.ranges, msg.angle_min, msg.angle_increment,
                             (msg.range_min, msg.range_max), *frame, self.center, self.size)
            self.record(topic, msg.header, hits=hits)

    def planar_frame(self, topic, header):
        frame = self.transform(topic, header)
        if frame is None:
            return None
        (x, y), (qx, qy, qz, qw) = frame
        return (x, y, math.atan2(2 * (qw*qz + qx*qy), 1 - 2 * (qy*qy + qz*qz)))

    def grid(self, topic, msg):
        frame = self.planar_frame(topic, msg.header)
        if frame is None:
            return
        info = msg.info
        p = info.origin.position
        xy = transform_xy(frame, (p.x, p.y))
        origin = (*xy, frame[2] + yaw(info.origin.orientation))
        data = np.frombuffer(msg.data, dtype=np.int8).reshape(info.height, info.width)
        counts = grid_counts(data, info.resolution, origin, self.center, self.size)
        if counts is not None:
            self.record(topic, msg.header, **counts)

    def odom(self, topic, msg):
        frame = self.planar_frame(topic, msg.header)
        if frame is None:
            return
        pose = msg.pose.pose
        p = pose.position
        self.record(topic, msg.header, map_xy=transform_xy(frame, (p.x, p.y)),
                    odom_xy=[p.x, p.y])

    def path(self, topic, msg):
        frame = self.planar_frame(topic, msg.header)
        if frame is None or not msg.poses:
            return
        points = [transform_xy(frame, (p.pose.position.x, p.pose.position.y)) for p in msg.poses]
        self.record(topic, msg.header, xy=[[round(x, 4), round(y, 4)] for x, y in points],
                    crossing_m=crossing_offset(points, self.start, self.goal, self.center))


class Experiment:
    def __init__(self, session, suite, config, node, executor):
        self.session = session
        self.suite = suite
        self.cfg = config
        self.node = node
        self.executor = executor
        self.sequence = 0

    def spin(self, seconds=0.05):
        self.executor.spin_once(timeout_sec=seconds)

    def wait(self, predicate, timeout, label):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < deadline:
            self.spin()
            if predicate():
                return
        raise TimeoutError(label)

    def scene(self, op, **kwargs):
        req_id = uuid.uuid4().hex
        commands = self.session / "scene_commands"
        request = commands / (req_id + ".tmp")
        write_result(request, dict(id=req_id, op=op, **kwargs))
        request.replace(commands / (req_id + ".request.json"))
        response = commands / (req_id + ".response.json")
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if response.is_file():
                data = json.loads(response.read_text(encoding="utf-8"))
                if data["id"] == req_id:
                    if "error" in data:
                        raise RuntimeError(data["error"])
                    return data["result"]
            self.spin(0.025)
        raise TimeoutError(f"Isaac Sim did not acknowledge {op}")

    def navigate(self, target, during=None):
        self.sequence += 1
        client = NavigateToPoseClient(*target, node_name=f"inspection_replanning_goal_{self.sequence}")
        self.executor.add_node(client)
        def spin_goal(seconds):
            self.spin(seconds)
            if during:
                during(client)
        started = time.monotonic()
        try:
            report = client.execute(self.cfg["goal_timeout_sec"], spin_goal)
            return dict(report, wall_sec=time.monotonic() - started,
                        navigation_sec=client.navigation_time_sec,
                        feedback_path_length_m=client.path_length_m, recoveries=client.recovery_count,
                        feedback_count=client.feedback_count, final_pose=client.final_pose)
        finally:
            self.executor.remove_node(client)
            client.destroy_node()

    def park(self, target):
        pose = self.node.pose()
        if math.dist(pose[:2], target[:2]) > 0.6:
            heading = math.atan2(target[1] - pose[1], target[0] - pose[0])
            print(f"Positioning Carter at {target}", flush=True)
            self.turn_to(heading)
            report = self.navigate([target[0], target[1], heading])
            if report["status"] != "succeeded":
                raise RuntimeError(f"Positioning failed: {report}")
        for _ in range(3):
            self.turn_to(target[2])
            pose = self.node.pose()
            distance = math.dist(pose[:2], target[:2])
            if (distance <= self.cfg["start_position_tolerance_m"]
                    and abs(math.remainder(target[2] - pose[2], 2*math.pi)) <= self.cfg["start_yaw_tolerance_rad"]):
                return pose
            if distance > 0.65:
                break
            # A final turn can shift the AMCL estimate. Correct a small residual
            # in the clear staging area and recheck the original tolerances.
            bearing = math.atan2(target[1] - pose[1], target[0] - pose[0])
            forward = abs(math.remainder(bearing - pose[2], 2*math.pi)) < math.pi/2
            self.turn_to(bearing if forward else bearing + math.pi)
            last = 0
            def positioned():
                nonlocal last
                delta = math.dist(self.node.pose()[:2], target[:2])
                if delta < 0.17:
                    return True
                if delta > 0.70:
                    raise RuntimeError("Lost localization during staging correction")
                if time.monotonic() - last > 0.045:
                    command = Twist()
                    command.linear.x = 0.12 if forward else -0.12
                    self.node.setup_velocity.publish(command)
                    last = time.monotonic()
                return False
            try:
                self.wait(positioned, 35, "Staging correction timed out")
            finally:
                self.node.setup_velocity.publish(Twist())
        raise RuntimeError(f"Start outside tolerance: {pose}, target {target}")

    def turn_to(self, angle):
        # Clear-scene positioning only. The recorder and measured Nav2 goal start afterwards.
        last = 0
        def aligned():
            nonlocal last
            delta = math.remainder(angle - self.node.pose()[2], 2 * math.pi)
            if abs(delta) < 0.055:
                return True
            if time.monotonic() - last > 0.04:
                msg = Twist()
                msg.angular.z = max(-0.65, min(0.65, 1.8 * delta))
                self.node.setup_velocity.publish(msg)
                last = time.monotonic()
            return False
        try:
            self.wait(aligned, 75, "Pre-trial heading alignment timed out")
        finally:
            self.node.setup_velocity.publish(Twist())
        until = time.monotonic() + 0.8
        self.wait(lambda: time.monotonic() >= until, 5, "settling after turn")

    def calibrate(self):
        self.scene("clear")
        observations = []
        for target in (self.cfg["goal"], self.cfg["start"]):
            measured = self.park(target)
            truth = self.scene("inspect")
            odom = self.node.tf.lookup_transform("odom", "base_link", Time()).transform
            observations.append(dict(map_pose=measured, odom_pose=[odom.translation.x, odom.translation.y,
                                      yaw(odom.rotation)], world_xy=truth["world_xyz"][:2]))
            write_result(self.suite / "calibration_points.json", observations)
        # AMCL can relocalize between poses. Odometry provides the continuous frame
        # for the two-point alignment; anchor it to the map at the measured start.
        world_from_odom = align_frames([p["odom_pose"][:2] for p in observations],
                                       [p["world_xy"] for p in observations])
        anchor = observations[-1]
        angle = world_from_odom[2] + anchor["odom_pose"][2] - anchor["map_pose"][2]
        rotated = transform_xy((0, 0, angle), anchor["map_pose"][:2])
        transform = (anchor["world_xy"][0] - rotated[0], anchor["world_xy"][1] - rotated[1], angle)
        self.box_xy = transform_xy(transform, self.node.center)
        self.box_yaw = transform[2]
        self.scene("camera", target_xy=self.box_xy)
        write_result(self.suite / "calibration.json", dict(points=observations, world_from_odom=world_from_odom,
                     world_from_map=transform,
                     box_world_xy=self.box_xy, stationary_contacts=truth["contacts"], bodies=truth["bodies"]))

    def clear_background(self):
        for client in self.node.clear_clients:
            self.wait(client.service_is_ready, 10, f"{client.srv_name} unavailable")
            future = client.call_async(ClearEntireCostmap.Request())
            self.wait(future.done, 10, f"{client.srv_name} timed out")
            future.result()
        since = time.time_ns()
        def cleared():
            for topic, field in (("/scan", "hits"), ("/global_costmap/costmap", "lethal"),
                                 ("/local_costmap/costmap", "lethal")):
                last = self.node.latest.get(topic, {})
                if last.get("wall_ns", 0) < since or last.get(field) != 0:
                    return False
            return True
        self.wait(cleared, 40, "No empty live scan and costmap reference at the box location")
        return {t: self.node.latest[t] for t in ("/scan", "/global_costmap/costmap", "/local_costmap/costmap")}

    def trial(self, name):
        scenario = name.rsplit("_", 1)[0]
        directory = self.suite / name
        directory.mkdir()
        self.scene("clear")
        self.node.phase = "setup"
        start_pose = self.park(self.cfg["start"])
        print(f"{name} start {start_pose}", flush=True)
        report = dict(trial=name, start_pose=start_pose, target=self.cfg["goal"], events=[])
        recorder = None
        recording_scene = False
        def event(kind, **fields):
            row = dict(kind=kind, wall_ns=time.time_ns(), clock_ns=self.node.clock_ns, **fields)
            report["events"].append(row)
            print(f"{name} {kind}", flush=True)
            return row
        def spawn():
            size = self.node.size
            truth = self.scene("spawn", world_xyz=[*self.box_xy, size[2] / 2],
                               size_xyz=size, yaw_rad=self.box_yaw)
            self.node.phase = "box_present"
            event("spawn", stage=truth)
        try:
            recorder = DiagnosticBagRecorder(directory / "bag", TOPICS + DIAGNOSTIC_TOPICS)
            self.executor.add_node(recorder)
            recorder.discover_and_subscribe(12, self.spin)
            missing = set(TOPICS) - recorder.topic_types.keys()
            if missing:
                raise RuntimeError(f"Missing recorder subscriptions: {sorted(missing)}")
            with (directory / "observations.jsonl").open("w", encoding="utf-8") as output:
                self.node.phase = "clear"
                self.node.output = output
                report["clear_reference"] = self.clear_background()
                self.scene("begin", trial=directory.relative_to(self.session).as_posix())
                recording_scene = True
                event("armed")
                if scenario == "static":
                    spawn()
                    def detected():
                        scan = self.node.latest.get("/scan", {})
                        cost = self.node.latest.get("/global_costmap/costmap", {})
                        local = self.node.latest.get("/local_costmap/costmap", {})
                        return (scan.get("phase") == cost.get("phase") == local.get("phase") == "box_present"
                                and scan.get("hits", 0) >= 2 and min(cost.get("lethal", 0), local.get("lethal", 0)) > 0)
                    self.wait(detected, 30, "Pre-goal LiDAR and costmap detection timed out")
                    event("pre_goal_detection", scan_ns=self.node.latest["/scan"]["wall_ns"],
                          global_ns=self.node.latest["/global_costmap/costmap"]["wall_ns"],
                          local_ns=self.node.latest["/local_costmap/costmap"]["wall_ns"])
                event("goal_sent")
                def during(client):
                    if scenario != "dynamic" or self.node.phase == "box_present" or not client.final_pose:
                        return
                    pose = client.final_pose
                    progress = math.dist((pose["x"], pose["y"]), start_pose[:2])
                    if progress >= self.cfg["dynamic_trigger_travel_m"]:
                        event("route_entered", travel_m=progress, map_pose=pose)
                        spawn()
                report["action"] = self.navigate(self.cfg["goal"], during)
                event("goal_finished", status=report["action"]["status"])
                until = time.monotonic() + 1.2
                self.wait(lambda: time.monotonic() >= until, 5, "post-goal capture")
                report["final_pose"] = self.node.pose()
        except Exception as error:
            report["error"] = str(error)
            raise
        finally:
            self.node.output = None
            if recorder is not None:
                report["topic_counts"] = recorder.topic_counts
                recorder.close()
                self.executor.remove_node(recorder)
                recorder.destroy_node()
            try:
                if recording_scene:
                    report["physics_video"] = self.scene("end")
                self.scene("clear")
            finally:
                report["tf_lookup_misses_cumulative"] = dict(self.node.tf_misses)
                write_result(directory / "trial.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--suite", default="trials")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--resume", action="store_true", help="Continue a suite in the same live scene")
    options = parser.parse_args()
    session = options.session.resolve()
    suite = (session / options.suite).resolve()
    if suite.parent != session:
        raise ValueError("--suite must be a directory name inside the session")
    config = yaml.safe_load(options.config.read_text(encoding="utf-8"))
    ready = json.loads((session / "scene_ready.json").read_text(encoding="utf-8"))
    if options.resume:
        if (json.loads((suite / "config.json").read_text()) != config
                or json.loads((suite / "scene.json").read_text()) != ready
                or (suite / "nav2_params.yaml").read_bytes() != NAV_PARAMS.read_bytes()):
            raise ValueError("Resume requires the same configuration and live scene")
    else:
        suite.mkdir()
        write_result(suite / "config.json", config)
        write_result(suite / "scene.json", ready)
        shutil.copyfile(NAV_PARAMS, suite / "nav2_params.yaml")
    rclpy.init()
    executor = SingleThreadedExecutor()
    node = None
    try:
        deadline = time.monotonic() + 120
        while True:
            health = NavigationHealthCheck()
            try:
                snapshot = health.collect(20)
                healthy, failures = evaluate_health(snapshot)
                write_result(suite / "health.json", dict(healthy=healthy, failures=failures, snapshot=snapshot))
            finally:
                health.destroy_node()
            if healthy:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Nav2 preflight failed: {failures}")
            time.sleep(1)
        node = Measurements(config)
        executor.add_node(node)
        runner = Experiment(session, suite, config, node, executor)
        runner.wait(lambda: "/scan" in node.latest and "/chassis/odom" in node.latest, 35, "sensor TF warmup")
        calibration = suite / "calibration.json"
        if options.resume and calibration.is_file():
            runner.scene("end")
            saved = json.loads(calibration.read_text())
            runner.box_xy = saved["box_world_xy"]
            runner.box_yaw = saved["world_from_map"][2]
            runner.scene("camera", target_xy=runner.box_xy)
        else:
            runner.calibrate()
        for scenario in ("baseline", "static", "dynamic"):
            for index in range(1, 4):
                name = f"{scenario}_{index:02d}"
                directory = suite / name
                if options.resume and directory.exists():
                    record = directory / "trial.json"
                    previous = json.loads(record.read_text()) if record.is_file() else {}
                    if ("error" not in previous and "final_pose" in previous and "physics_video" in previous
                            and (directory / "bag/metadata.yaml").is_file() and (directory / "frame_times.json").is_file()):
                        continue
                    archive = suite / "attempts"
                    archive.mkdir(exist_ok=True)
                    directory.rename(archive / f"{name}_{time.time_ns()}")
                runner.trial(name)
    finally:
        if node is not None:
            executor.remove_node(node)
            node.destroy_node()
        executor.shutdown()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
