"""Check depth-sign interpretation and multi-view persistence."""

import unittest

import numpy as np

from server.twin_update.evidence import Frame, link_additions, signed_changes, world_mask
from server.twin_update.evaluate import quality_gate


def frame(depth):
    h, w = depth.shape
    return Frame(np.zeros((h, w, 3), dtype=np.uint8), depth, np.eye(4),
                 {"width": w, "height": h, "fx": 50., "fy": 50., "cx": w / 2, "cy": h / 2})


class ChangeEvidenceTest(unittest.TestCase):
    def test_distinguishes_foreground_from_exposed_background(self):
        before = np.full((64, 64), 3., dtype=np.float32)
        current = before.copy()
        current[12:28, 12:28] = 2.
        current[35:51, 35:51] = 4.
        old, nearer, farther = signed_changes(frame(before), frame(current))
        self.assertTrue(nearer[20, 20])
        self.assertTrue(farther[43, 43])
        self.assertFalse(nearer[43, 43])
        self.assertFalse(farther[20, 20])
        self.assertTrue(world_mask(old, frame(current), [[0, 0, 2.9], [1, 1, 3.1]])[43, 43])

    def test_invalid_depth_cannot_vote_for_removal(self):
        before = np.full((32, 32), 2.5, dtype=np.float32)
        current = np.full_like(before, np.inf)
        _, near, far = signed_changes(frame(before), frame(current))
        self.assertFalse(near.any())
        self.assertFalse(far.any())

    def test_repeated_observation_from_one_visit_does_not_confirm(self):
        obs = {"view": 0, "votes": {"barrel": .8}, "center": np.array([0., 0., .4])}
        self.assertEqual(len(link_additions([obs, obs])[0]), 1)
        self.assertEqual(len(link_additions([obs, {**obs, "view": 1, "votes": {"hand truck": .2}}])[0]), 2)
        self.assertEqual(len(link_additions([obs, {**obs, "view": 1, "center": np.array([5., 3., .4])}])), 2)

    def test_heldout_quality_requires_visible_edit_and_background_preservation(self):
        baseline = {"holdout": True, "compared_depth_pixels": 98, "changed_pixels": 100,
                    "rgb_mae_before": .3, "rgb_mae_after": .15, "depth_mae_before_m": 1.,
                    "depth_mae_after_m": .5, "object_alpha_before": 0., "object_alpha_after": 60.,
                    "outside_edit_rgb_mae": .003}
        self.assertTrue(quality_gate([baseline], "add"))
        self.assertFalse(quality_gate([{**baseline, "object_alpha_after": 0.}], "add"))
        self.assertFalse(quality_gate([{**baseline, "outside_edit_rgb_mae": .02}], "add"))


if __name__ == "__main__":
    unittest.main()
