"""Snapshot the Nav2 costmap and check one path from the current pose."""

from math import atan2, cos, hypot, sin
import time

from action_msgs.msg import GoalStatus
from nav2_msgs.action import ComputePathToPose
from nav_msgs.msg import OccupancyGrid
import numpy as np
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile

from server.task_planning.observation_pose import Costmap


class RosPath:
    def __init__(self, node, spin, costmap_topic="/global_costmap/costmap",
                 action="/compute_path_to_pose", planner="GridBased", timeout=6):
        self.spin = spin
        self.planner = planner
        self.timeout = timeout
        self.message = None
        self.received_at = 0.0
        self.subscription = node.create_subscription(
            OccupancyGrid, costmap_topic, self.receive,
            QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL),
        )
        self.client = ActionClient(node, ComputePathToPose, action)

    def receive(self, message):
        if message.info.width > 0 and message.info.height > 0:
            self.message = message
            self.received_at = time.monotonic()

    def snapshot(self, received_after=0.0):
        deadline = time.monotonic() + self.timeout
        while (self.message is None or self.received_at <= received_after) and time.monotonic() < deadline:
            self.spin(0.1)
        if self.message is None or self.received_at <= received_after:
            raise RuntimeError("No current Nav2 costmap")
        message = self.message
        if message.header.frame_id != "map":
            raise ValueError("Costmap frame must be map")
        info = message.info
        origin = info.origin
        if abs(origin.orientation.x) > 1e-6 or abs(origin.orientation.y) > 1e-6:
            raise ValueError("Expected a planar costmap origin")
        yaw = 2 * atan2(origin.orientation.z, origin.orientation.w)
        return Costmap(np.asarray(message.data).reshape(info.height, info.width),
                       info.resolution, (origin.position.x, origin.position.y, yaw))

    def wait(self, future):
        deadline = time.monotonic() + self.timeout
        while not future.done() and time.monotonic() < deadline:
            self.spin(0.1)
        return future.result() if future.done() else None

    def compute(self, pose):
        if not self.client.wait_for_server(timeout_sec=self.timeout):
            return {"status": "planner_unavailable"}
        goal = ComputePathToPose.Goal()
        goal.goal.header.frame_id = "map"
        goal.goal.pose.position.x = pose["x_m"]
        goal.goal.pose.position.y = pose["y_m"]
        goal.goal.pose.orientation.z = sin(pose["yaw_rad"] / 2)
        goal.goal.pose.orientation.w = cos(pose["yaw_rad"] / 2)
        goal.planner_id = self.planner
        goal.use_start = False
        accepted = self.wait(self.client.send_goal_async(goal))
        if accepted is None:
            return {"status": "path_goal_timeout"}
        if not accepted.accepted:
            return {"status": "path_goal_rejected"}
        result = self.wait(accepted.get_result_async())
        if result is None:
            accepted.cancel_goal_async()
            return {"status": "path_result_timeout"}
        result_code = result.result.error_code
        points = result.result.path.poses
        if result.status != GoalStatus.STATUS_SUCCEEDED or result_code != 0 or not points:
            return {"status": "no_valid_path", "error_code": result_code, "detail": result.result.error_msg}
        coords = [(p.pose.position.x, p.pose.position.y) for p in points]
        dx, dy = coords[-1][0] - pose["x_m"], coords[-1][1] - pose["y_m"]
        if hypot(dx, dy) > .30:
            return {"status": "path_ends_before_pose", "endpoint_error_m": hypot(dx, dy)}
        distance = sum(hypot(x - a, y - b) for (x, y), (a, b) in zip(coords, coords[1:]))
        return {"status": "reachable", "length_m": distance, "points": len(coords)}
