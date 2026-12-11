"""The robot-depth floor mask shared by capture, training and evaluation."""

from math import atan2

import numpy as np

from tools.scene_coverage.coverage import points


def on_floor(xyz, region):
    return (np.abs(xyz[:, 2] - region['floor_z_m']) <= region['z_tolerance_m']) & (
        (xyz[:, :2] >= region['xy_min']) & (xyz[:, :2] <= region['xy_max'])).all(axis=1)


def floor_pixels(depth, pose, k, region, stride=1):
    xyz, _, y, x = points(depth, pose, k, stride, region['max_depth_m'])
    selected = on_floor(xyz, region)
    return y[selected], x[selected]


def floor_poses(xy, aim, offsets):
    return [[x, y, atan2(aim[1] - y, aim[0] - x) + offset] for offset in offsets for x, y in xy]
