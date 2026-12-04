"""Regression tests for parser validation, retrieval and standoff planning."""

import json
from types import SimpleNamespace
import unittest

import numpy as np

from .observation_pose import Costmap, WorldFromMap, select_observation_pose
from .query_parser import parse_task
from .semantic_query import query_memory, scored_relation
from .task_schema import normalize


def draft(category="forklift", color=None, relations=()):
    return {
        "intent": "find", "target": {"category": category, "attributes": {"color": color} if color else {}},
        "relations": list(relations), "unsupported_relations": [],
    }


def item(identifier, label, color, x, y, z=1.0):
    return {
        "cluster_id": identifier, "label": label, "confidence": 0.8,
        "color": {"name": color, "fraction": 0.7}, "observation_count": 5,
        "center_world_m": [x, y, z], "bbox_world_m": [[x - 0.25, y - 0.25, z - 0.25], [x + 0.25, y + 0.25, z + 0.25]],
        "representative_views": [],
    }


class ObjectQueryTest(unittest.TestCase):
    def test_normalization_does_not_leak_reference_color(self):
        payload = draft("fork truck", relations=[
            {"type": "near", "reference_category": "drum", "reference_color": "파란색"},
        ])
        task = normalize(json.dumps(payload), "alias_test", "파란 드럼통 근처 지게차를 찾아줘")
        self.assertEqual(task["target"], {"category": "forklift", "attributes": {}})
        self.assertEqual(task["relations"], [{"type": "near", "reference_category": "barrel", "reference_color": "blue"}])

    def test_coordinate_and_unstated_color_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "additional|Additional"):
            normalize(json.dumps({**draft(), "coordinates": [0, 1]}), "xyz", "Find the forklift")
        with self.assertRaisesRegex(ValueError, "absent"):
            normalize(json.dumps(draft(color="red")), "color", "Find the forklift")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            normalize('{"intent":"find","intent":"verify"}', "duplicate", "Find the forklift")

    def test_known_equivalent_json_layout_normalizes_without_dropping_evidence(self):
        payload = draft()
        payload["target"]["relations"] = [
            {"type": "next_to", "reference_category": "barrel", "attributes": {"color": "orange"}},
        ]
        del payload["relations"]
        task = normalize(json.dumps(payload), "layout", "주황색 드럼통 옆의 지게차를 찾아줘")
        self.assertEqual(task["relations"], [
            {"type": "next_to", "reference_category": "barrel", "reference_color": "orange"},
        ])
        payload["target"]["coordinates"] = [1, 2]
        with self.assertRaises(ValueError):
            normalize(json.dumps(payload), "layout", "주황색 드럼통 옆의 지게차를 찾아줘")

    def test_retry_is_limited_to_one_and_is_recorded(self):
        prompts = []

        def invalid(instruction, previous):
            prompts.append(previous)
            return "prose"

        result = parse_task(invalid, "fail", "Find the forklift")
        self.assertEqual(result["status"], "parser_failed")
        self.assertEqual(len(result["attempts"]), 2)
        self.assertIsNone(prompts[0])
        self.assertIn("error", prompts[1])

        def recover(instruction, previous):
            return json.dumps(draft()) if previous else "not JSON"

        success = parse_task(recover, "retry", "Find the forklift")
        self.assertEqual(success["status"], "parsed")
        self.assertEqual(len(success["attempts"]), 2)

    def test_detected_unsupported_relation_blocks_approach(self):
        memory = SimpleNamespace(clusters=[item("fork", "forklift", "yellow", 1, 0)])
        task = normalize(json.dumps(draft()), "between", "Find the forklift between the drums")
        self.assertEqual(task["unsupported_relations"], ["between"])
        result = query_memory(task, memory)
        self.assertEqual(result["status"], "unsupported_request")
        self.assertFalse(result["candidates"])

    def test_missing_reference_returns_only_unresolved_hints(self):
        memory = SimpleNamespace(clusters=[item("fork", "forklift", "yellow", 1, 0)])
        payload = draft(relations=[{"type": "near", "reference_category": "entrance"}])
        task = normalize(json.dumps(payload), "door", "Find the forklift near the entrance")
        result = query_memory(task, memory)
        self.assertEqual(result["status"], "missing_reference")
        self.assertFalse(result["candidates"][0]["eligible_for_approach_planning"])

    def test_direction_with_and_without_a_live_frame(self):
        memory = SimpleNamespace(clusters=[
            item("east", "forklift", "yellow", 2, 0),
            item("west", "forklift", "yellow", -2, 0),
            item("ref", "barrel", "red", 0, 0),
        ])
        payload = draft(color="yellow", relations=[{"type": "right_of", "reference_category": "barrel"}])
        task = normalize(json.dumps(payload), "unknown_frame", "Find the yellow forklift right of the barrel")
        self.assertEqual(query_memory(task, memory)["status"], "needs_reference_frame")
        payload["relations"][0]["frame"] = "map"
        task = normalize(json.dumps(payload), "map_frame", "Find the yellow forklift right of the barrel in map coordinates")
        ranked = query_memory(task, memory, map_yaw_world_rad=0)
        self.assertEqual(ranked["status"], "matched")
        self.assertEqual([row["cluster_id"] for row in ranked["candidates"]], ["east"])

    def test_on_requires_world_overlap_and_bbox_contact(self):
        base = item("pallet", "wooden pallet", "orange", 0, 0, 0.25)
        good = item("box", "cardboard box", "brown", 0, 0, 0.75)
        no_overlap = item("away", "cardboard box", "brown", 2, 0, 0.75)
        self.assertEqual(scored_relation(good, base, {"type": "on"}, None), 1)
        self.assertIsNone(scored_relation(no_overlap, base, {"type": "on"}, None))

    def test_planner_requires_context_and_successful_path_check(self):
        target = {**item("fork", "forklift", "yellow", 0, 0), "coordinate_frame": "Isaac Sim world",
                  "eligible_for_approach_planning": True}
        self.assertEqual(select_observation_pose(target)["status"], "awaiting_navigation_context")
        costmap = Costmap(np.zeros((120, 120), dtype=np.int16), 0.1, (-6, -6, 0))
        transform = WorldFromMap(0.4, -0.3, 0.2)
        missed = select_observation_pose(target, transform, costmap, lambda _: None, max_checks=3)
        self.assertEqual(missed, {"status": "no_reachable_pose", "goal": None, "path_checks": 3})
        seen = []
        ready = select_observation_pose(target, transform, costmap, lambda pose: seen.append(pose) or 1.2, max_checks=3)
        self.assertEqual(ready["status"], "path_checked")
        self.assertEqual(ready["goal"]["verified_path_length_m"], 1.2)
        self.assertEqual(ready["goal"]["frame_id"], "map")
        self.assertEqual(len(seen), 3)
        self.assertGreaterEqual(ready["goal"]["clearance_m"], 0.75)

    def test_observation_pose_respects_unknown_cells(self):
        target = {**item("ref", "barrel", "blue", 0, 0), "coordinate_frame": "Isaac Sim world",
                  "eligible_for_approach_planning": True}
        costmap = Costmap(np.full((120, 120), -1, dtype=np.int16), 0.1, (-6, -6, 0))
        result = select_observation_pose(target, WorldFromMap(0, 0, 0), costmap, self.fail)
        self.assertEqual(result, {"status": "no_reachable_pose", "goal": None, "path_checks": 0})

    def test_inflation_is_clearance_cost_without_blocking_camera_ray(self):
        cells = np.zeros((5, 6), dtype=np.int16)
        cells[2, 3] = 99
        line = ((1.5, 2.5), (4.5, 2.5))
        inflated = Costmap(cells, 1.0, (0, 0, 0))
        self.assertTrue(inflated.visible(*line))
        self.assertLess(inflated.distance_to_obstacle((3.5, 2.5)), 0.75)
        for blocked in (100, -1):
            cells[2, 3] = blocked
            self.assertFalse(Costmap(cells, 1.0, (0, 0, 0)).visible(*line))


if __name__ == "__main__":
    unittest.main()
