"""Small in-process rosbag recorder used by bounded navigation trials."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
import time
from typing import Any

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from rclpy.serialization import serialize_message
import rosbag2_py
from rosidl_runtime_py.utilities import get_message


DEFAULT_BAG_TOPICS = (
    "/clock",
    "/tf",
    "/tf_static",
    "/chassis/odom",
    "/plan",
    "/plan_raw",
    "/plan_smoothed",
    "/local_plan",
    "/local_plan_raw",
    "/cmd_vel",
    "/cmd_vel_nav",
    "/cmd_vel_smoothed",
    "/collision_monitor_state",
)


BAG_TOPIC_GROUPS = {
    "clock": ("/clock",),
    "tf": ("/tf",),
    "odom": ("/chassis/odom",),
    "global_plan": ("/plan", "/plan_raw", "/plan_smoothed"),
    "local_plan": ("/local_plan", "/local_plan_raw"),
    "cmd_vel": ("/cmd_vel", "/cmd_vel_nav", "/cmd_vel_smoothed"),
}


def evaluate_bag_coverage(topic_counts: dict[str, int]) -> tuple[bool, list[str]]:
    """Check that every required diagnostic topic group has messages."""
    missing = [
        group
        for group, candidates in BAG_TOPIC_GROUPS.items()
        if not any(topic_counts.get(topic, 0) > 0 for topic in candidates)
    ]
    return not missing, missing


def _subscription_qos(topic: str) -> QoSProfile:
    if topic in ("/tf_static", "/map"):
        return QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
    return QoSProfile(
        history=HistoryPolicy.KEEP_LAST,
        depth=100,
        reliability=ReliabilityPolicy.BEST_EFFORT,
        durability=DurabilityPolicy.VOLATILE,
        lifespan=Duration(seconds=0),
    )


class DiagnosticBagRecorder(Node):
    """Record selected live topics into a SQLite3 bag in the same context."""

    def __init__(self, output: Path, topics: Iterable[str]) -> None:
        super().__init__("rx_step03_diagnostic_bag")
        self.output = output.resolve()
        if self.output.exists():
            raise FileExistsError(f"bag output already exists: {self.output}")

        self._requested_topics = tuple(dict.fromkeys(topics))
        self._writer = rosbag2_py.SequentialWriter()
        self._writer.open(
            rosbag2_py.StorageOptions(
                uri=str(self.output),
                storage_id="sqlite3",
                max_cache_size=0,
            ),
            rosbag2_py.ConverterOptions("", ""),
        )
        # rclpy.node.Node owns ``_subscriptions`` as an internal list.  Keep
        # our topic lookup under a distinct name so create_subscription() can
        # register handles in the Node normally.
        self._topic_subscriptions: dict[str, Any] = {}
        self.topic_types: dict[str, str] = {}
        self.topic_counts: dict[str, int] = {}
        self._closed = False

    def discover_and_subscribe(
        self,
        timeout_sec: float,
        spin_once: Callable[[float], None],
    ) -> None:
        """Subscribe to requested topics that appear before the deadline."""
        deadline = time.monotonic() + timeout_sec
        while rclpy.ok() and time.monotonic() < deadline:
            graph = dict(self.get_topic_names_and_types())
            for topic in self._requested_topics:
                if topic in self._topic_subscriptions or topic not in graph:
                    continue
                type_names = graph[topic]
                if len(type_names) != 1:
                    continue
                type_name = type_names[0]
                message_type = get_message(type_name)
                self._writer.create_topic(
                    rosbag2_py.TopicMetadata(
                        id=0,
                        name=topic,
                        type=type_name,
                        serialization_format="cdr",
                    )
                )
                callback = self._make_callback(topic)
                self._topic_subscriptions[topic] = self.create_subscription(
                    message_type,
                    topic,
                    callback,
                    _subscription_qos(topic),
                )
                self.topic_types[topic] = type_name
                self.topic_counts[topic] = 0

            spin_once(0.1)
            if all(
                any(
                    candidate in self._topic_subscriptions
                    for candidate in candidates
                )
                for candidates in BAG_TOPIC_GROUPS.values()
            ):
                break

    def _make_callback(self, topic: str) -> Callable[[Any], None]:
        def callback(message: Any) -> None:
            self._writer.write(
                topic,
                serialize_message(message),
                self.get_clock().now().nanoseconds,
            )
            self.topic_counts[topic] += 1

        return callback

    def close(self) -> None:
        if self._closed:
            return
        self._writer.close()
        self._closed = True
