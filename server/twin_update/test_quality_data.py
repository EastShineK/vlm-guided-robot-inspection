"""Regression checks for native-resolution geometry and holdout isolation."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from server.twin_update.quality_data import context_seeds, edit_window, frame_spec, image, patch_samples


class SensorQualityTest(unittest.TestCase):
    def test_context_seeds_consume_only_training_depth(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            rgb, depth = root / "rgb.png", root / "depth.npy"
            Image.fromarray(np.full((48, 64, 3), 96, dtype=np.uint8)).save(rgb)
            np.save(depth, np.full((48, 64), 2., dtype=np.float32))
            k = {"fx": 41.6, "fy": 41.6, "cx": 32., "cy": 24., "width": 64, "height": 48}
            train = frame_spec("train", "focus", "reference", "train", rgb, depth, np.eye(4), k)
            holdout = frame_spec("holdout", "focus", "reference", "test",
                                 root / "unused_rgb.png", root / "unused_depth.npy", np.eye(4), k)
            xyz, color = context_seeds([train, holdout], np.asarray([[20., 20., 20.]]), 100,
                                       np.random.default_rng(3))
            self.assertTrue(np.all(xyz[:, 2] == 2.))
            self.assertTrue(np.all(color == 96))
            self.assertEqual(image(train).rgb.shape, (48, 64, 3))

    def test_patch_does_not_train_with_only_holdout_views(self):
        intrinsic = {"fx": 41.6, "fy": 41.6, "cx": 32., "cy": 24., "width": 64, "height": 48}
        case = frame_spec("0001_a", "focus", "a", "test", Path("unused"), Path("unused"), np.eye(4), intrinsic)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            patch_samples([case], {}, ((0., 0., 0.), (1., 1., 1.)))

    def test_edit_crop_stays_within_the_original_intrinsics_rectangle(self):
        mask = np.zeros((960, 1280), dtype=bool)
        mask[2:10, 1266:1275] = True
        self.assertEqual(edit_window(mask), (0, 58, 1218, 1280))


if __name__ == "__main__":
    unittest.main()
