"""Regression tests for benchmark footprint filtering and in-place verification."""

import unittest

import numpy as np

from server.inspection_evaluation.aggregate import score
from server.inspection_evaluation.protocol import non_floor_contacts
from server.task_planning.observation_pose import Costmap, WorldFromMap, select_observation_pose


class ObservationPoseTest(unittest.TestCase):
    def test_inflation_does_not_hide_free_footprint(self):
        cells = np.full((100, 100), 88)
        cells[[0, -1], :] = 100
        cells[:, [0, -1]] = 100
        grid = Costmap(cells, .1, (0, 0, 0))
        candidate = {
            "eligible_for_approach_planning": True, "coordinate_frame": "Isaac Sim world",
            "bbox_world_m": [[4.8, 4.8, .1], [5.2, 5.2, 1.2]],
        }
        calibration = WorldFromMap(0, 0, 0)
        baseline = select_observation_pose(candidate, calibration, grid, lambda _: 1.)
        self.assertEqual(baseline["path_checks"], 0)
        diagnostics = []
        physical = select_observation_pose(candidate, calibration, grid, lambda _: 1.,
                                           footprint=(.39, .857, .50), diagnostics=diagnostics)
        self.assertEqual(physical["status"], "path_checked")
        self.assertEqual(len(diagnostics), 48)

    def test_footprint_accounts_for_yaw_and_unknown_cells(self):
        cells = np.zeros((100, 100), dtype=int)
        cells[50, 43] = -1
        grid = Costmap(cells, .1, (0, 0, 0))
        self.assertFalse(grid.footprint_free((5., 5.), 0., (.39, .857, .50)))
        self.assertTrue(grid.footprint_free((5., 5.), np.pi, (.39, .857, .50)))

    def test_in_place_verification_counts_the_first_move_as_reobservation(self):
        candidate = {"label": "barrel", "center_world_m": [0., 0., 0.],
                     "bbox_world_m": [[-.2, -.2, -.2], [.2, .2, .2]]}
        nav = {"status": "succeeded", "feedback_path_length_m": 2.3, "wall_time_sec": 10.,
               "recoveries": 0, "obstacle_activation": None}
        row = {"id": "test_occlusion", "method": "semantic_gs", "split": "development", "category": "occluded",
               "terminal": "verified", "selected": candidate, "contact_reports": 0,
               "navigation": [nav], "reobservation_navigation": nav}
        outcome = score(row, {"targets": [candidate]}, 1.)
        self.assertTrue(outcome["success"])
        self.assertTrue(outcome["reobservation_navigation_success"])
        self.assertAlmostEqual(outcome["reobservation_path_m"], 2.3)

    def test_floor_decal_filter_keeps_other_contact_paths(self):
        floor = "/World/SM_FloorDecal_Keepclear"
        self.assertEqual(non_floor_contacts({floor + "/Mesh": 207, floor + "_Unclassified": 2, "/World/Box": 3},
                                            {floor: [.0001, .0001]}),
                         {floor + "_Unclassified": 2, "/World/Box": 3})


if __name__ == "__main__":
    unittest.main()
