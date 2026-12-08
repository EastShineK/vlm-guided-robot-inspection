"""Exercise geometry, single-move state transitions and safe refusal."""

import json
from math import pi
from pathlib import Path
import unittest

import numpy as np

from .observation_pose import Costmap, WorldFromMap
from .reobservation import ObservationState, camera_at, effective_decision, plan_reobservation, view_quality


CONFIG = Path(__file__).resolve().parents[2] / "configs/active_reobservation/warehouse_scenarios.json"
POLICY = json.loads(CONFIG.read_text(encoding="utf-8"))["policy"]
CAMERA = np.array([[0, 0, 1, .14], [-1, 0, 0, .0], [0, -1, 0, .35], [0, 0, 0, 1.]])
TARGET = {"coordinate_frame": "Isaac Sim world", "center_world_m": [0, 0, 1.0],
          "bbox_world_m": [[-.10, -.15, .76], [.10, .15, 1.25]]}
INTRINSICS = {"fx": 416, "fy": 416, "cx": 320, "cy": 240, "width": 640, "height": 480}
BASELINE = {"occluded": False, "too_small": False}


class ReobservationTest(unittest.TestCase):
    def test_motion_requires_a_reachable_pose(self):
        state = ObservationState("task", "cluster")
        state.observe("uncertain", ["red appearance"])
        self.assertEqual(state.state, "PLAN_REOBSERVATION")
        self.assertFalse(state.dispatch(None))
        self.assertEqual(state.transitions[-1]["reason"], "no_reachable_reobservation")
        self.assertEqual(state.reobservation_count, 0)

    def test_loop_ends_after_one_new_view(self):
        state = ObservationState("task", "cluster")
        state.observe("uncertain", ["visible target"])
        self.assertTrue(state.dispatch({"goal_id": "goal", "reachable": True}))
        state.arrived({"status": "succeeded"})
        state.observe("uncertain", [])
        self.assertEqual(state.verification_count, 2)
        self.assertEqual(state.reobservation_count, 1)
        self.assertEqual(state.state, "FAILED")
        with self.assertRaises(ValueError):
            state.dispatch({"goal_id": "another", "reachable": True})

    def test_verified_and_rejected_commands_need_no_second_view(self):
        for decision, status in (("verified", "SUCCESS"), ("rejected", "FAILED")):
            state = ObservationState("task", "cluster")
            state.observe(decision, [])
            self.assertEqual(state.state, status)
            self.assertEqual(state.reobservation_count, 0)

    def test_foreground_occlusion_and_small_target_can_override_verification(self):
        hint = {"gaze_uv": [40, 40], "box_xyxy": [32, 28, 48, 55], "optical_z_m": 3.0}
        quality = view_quality(hint, np.full((80, 80), 2.3, dtype=float), POLICY)
        self.assertTrue(quality["occluded"])
        self.assertFalse(quality["too_small"])
        verdict = {"decision": "verified", "confidence": 1.0, "matched_evidence": ["red"], "missing_evidence": [],
                   "contradicting_evidence": []}
        self.assertEqual(effective_decision(verdict, quality, .75), "uncertain")
        self.assertEqual(effective_decision(verdict, BASELINE, .75), "verified")
        hint["box_xyxy"][2] = 41
        quality = view_quality(hint, np.full((80, 80), 3.0, dtype=float), POLICY)
        self.assertTrue(quality["too_small"])

    def test_geometry_prioritizes_distinct_closer_view_with_checked_path(self):
        grid = Costmap(np.zeros((140, 140)), .1, (-7, -7, 0))
        found = []
        def solve(pose):
            found.append(pose)
            return {"status": "reachable", "length_m": 2.0}
        plan = plan_reobservation(
            TARGET, WorldFromMap(0, 0, 0), grid, camera_at((5, 0), pi, CAMERA), CAMERA, INTRINSICS,
            {"occluded": False, "too_small": True}, [], POLICY, solve,
        )
        self.assertEqual(len(plan["candidates"]), len(POLICY["angles_deg"]) * len(POLICY["radii_m"]))
        self.assertEqual(len(found), POLICY["max_path_checks"])
        self.assertGreaterEqual(plan["selected"]["camera_baseline_deg"], POLICY["minimum_baseline_deg"])
        self.assertLess(plan["selected"]["camera_range_m"], 4.75)
        self.assertEqual(plan["status"], "path_checked")

    def test_keepout_prevents_all_path_queries_and_motion(self):
        grid = Costmap(np.zeros((140, 140)), .1, (-7, -7, 0))
        plan = plan_reobservation(
            TARGET, WorldFromMap(0, 0, 0), grid, camera_at((5, 0), pi, CAMERA), CAMERA, INTRINSICS,
            BASELINE, [], POLICY, self.fail, keepout_m=4.0,
        )
        self.assertEqual(plan["status"], "no_reachable_reobservation")
        self.assertTrue(all(row["rejection_reason"] == "fixture_keepout" for row in plan["candidates"]))


if __name__ == "__main__":
    unittest.main()
