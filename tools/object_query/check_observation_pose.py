"""Check one retrieved object's standoff pose with LOCAL Nav2."""

import argparse
import json
from math import atan2, cos, hypot, sin
from pathlib import Path
import sys
import time


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--request-result", type=Path, required=True)
    cli.add_argument("--cluster-id", required=True)
    cli.add_argument("--world-from-map", nargs=3, type=float, metavar=("X_M", "Y_M", "YAW_RAD"), required=True)
    cli.add_argument("--costmap-topic", default="/global_costmap/costmap")
    cli.add_argument("--planner-action", default="/compute_path_to_pose")
    cli.add_argument("--planner-id", default="GridBased")
    cli.add_argument("--timeout-sec", type=float, default=5)
    cli.add_argument("--standoff-m", nargs="+", type=float, default=(0.95, 1.35, 1.75))
    cli.add_argument("--output", type=Path)
    cli.add_argument("--costmap-output", type=Path)
    args = cli.parse_args()
    if not 0 < args.timeout_sec <= 20:
        cli.error("--timeout-sec must be greater than zero and at most 20")

    def publish(result):
        text = json.dumps(result, indent=2) + "\n"
        if args.output:
            temporary = args.output.with_suffix(args.output.suffix + ".tmp")
            temporary.write_text(text, encoding="utf-8")
            temporary.replace(args.output)
        print(text, end="")

    request = json.loads(args.request_result.read_text(encoding="utf-8"))
    candidate = next((item for item in request["query"]["candidates"] if item["cluster_id"] == args.cluster_id), None)
    if not candidate or not candidate["eligible_for_approach_planning"]:
        publish({"status": "query_unresolved", "goal": None})
        return 2

    import numpy as np
    import rclpy
    from action_msgs.msg import GoalStatus
    from nav_msgs.msg import OccupancyGrid
    from nav2_msgs.action import ComputePathToPose
    from rclpy.action import ActionClient
    from rclpy.qos import DurabilityPolicy, QoSProfile

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from server.task_planning.observation_pose import Costmap, WorldFromMap, select_observation_pose

    rclpy.init(args=[])
    node = rclpy.create_node("object_query_observation_pose")
    try:
        grid_message = None

        def receive(message):
            nonlocal grid_message
            grid_message = message

        node.create_subscription(OccupancyGrid, args.costmap_topic, receive,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        deadline = time.monotonic() + args.timeout_sec
        while grid_message is None and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.1)
        client = ActionClient(node, ComputePathToPose, args.planner_action)
        if grid_message is None or not client.wait_for_server(timeout_sec=args.timeout_sec):
            publish({"status": "awaiting_navigation_context", "goal": None})
            return 2
        if grid_message.header.frame_id != "map":
            raise ValueError("Global costmap must be published in the map frame")
        info = grid_message.info
        origin = info.origin
        if abs(origin.orientation.x) > 1e-6 or abs(origin.orientation.y) > 1e-6:
            raise ValueError("Global costmap origin must be planar")
        yaw = 2 * atan2(origin.orientation.z, origin.orientation.w)
        grid = Costmap(np.asarray(grid_message.data).reshape(info.height, info.width),
                       info.resolution, (origin.position.x, origin.position.y, yaw))
        if args.costmap_output:
            np.savez_compressed(args.costmap_output, cells=grid.cells, resolution=grid.resolution,
                                origin=(origin.position.x, origin.position.y, yaw))

        def wait(future):
            rclpy.spin_until_future_complete(node, future, timeout_sec=args.timeout_sec)
            return future.result() if future.done() else None

        def compute_path(pose):
            goal = ComputePathToPose.Goal()
            goal.goal.header.frame_id = "map"
            goal.goal.pose.position.x = pose["x_m"]
            goal.goal.pose.position.y = pose["y_m"]
            goal.goal.pose.orientation.z = sin(pose["yaw_rad"] / 2)
            goal.goal.pose.orientation.w = cos(pose["yaw_rad"] / 2)
            goal.planner_id = args.planner_id
            goal.use_start = False
            handle = wait(client.send_goal_async(goal))
            if handle is None or not handle.accepted:
                return None
            result = wait(handle.get_result_async())
            if result is None:
                handle.cancel_goal_async()
                return None
            points = result.result.path.poses
            if result.status != GoalStatus.STATUS_SUCCEEDED or result.result.error_code != 0 or not points:
                return None
            coordinates = [(point.pose.position.x, point.pose.position.y) for point in points]
            return sum(hypot(x - a, y - b) for (x, y), (a, b) in zip(coordinates, coordinates[1:]))

        result = select_observation_pose(candidate, WorldFromMap(*args.world_from_map), grid, compute_path,
                                         standoffs_m=tuple(args.standoff_m))
        publish(result)
        return 0 if result["goal"] else 2
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
