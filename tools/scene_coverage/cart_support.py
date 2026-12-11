"""Measure near and multi-direction robot sensor support for an observed cart."""

from math import atan2

import numpy as np

from tools.scene_coverage.coverage import orientation_bins, points
from tools.scene_coverage.dataset import observation


def cart_mask(xyz, bounds):
    return ((xyz >= bounds[0]) & (xyz <= bounds[1])).all(axis=1) & (xyz[:, 2] > .075)


def reference_points(views, bounds):
    found = {'all': [], 'south': []}
    for row in views:
        xyz, _, _, _ = points(*observation(row), 24, 6.)
        xyz = xyz[cart_mask(xyz, bounds)]
        found['all'].append(xyz)
        if np.asarray(row['T_world_camera'])[1, 3] < bounds[0][1]:
            found['south'].append(xyz)
    samples = {key: np.concatenate(rows) for key, rows in found.items() if rows}
    if any(len(samples.get(name, ())) < 100 for name in ('all', 'south')):
        raise ValueError('Too little registered robot depth evidence on the cart to assess capture gaps')
    return samples


def sensor_support(samples, views):
    counts = np.zeros(len(samples), dtype=np.int32)
    dirs = np.zeros(len(samples), dtype=np.int32)
    for row in views:
        pose = np.asarray(row['T_world_camera'])
        origin = pose[:3, 3]
        optical = (samples - origin) @ pose[:3, :3]
        ids = np.flatnonzero((optical[:, 2] >= .12) & (optical[:, 2] <= 3.5))
        x, y, z = optical[ids].T
        k = row['intrinsics']
        u = np.rint(k['fx'] * x / z + k['cx']).astype(int)
        v = np.rint(k['fy'] * y / z + k['cy']).astype(int)
        valid = (u >= 2) & (u < k['width'] - 2) & (v >= 2) & (v < k['height'] - 2)
        if not valid.any():
            continue
        depth = np.load(row['depth'], allow_pickle=False, mmap_mode='r')[v[valid], u[valid]]
        ids, z = ids[valid], z[valid]
        agrees = np.isfinite(depth) & (np.abs(depth - z) <= np.maximum(.045, .015 * z))
        ids = ids[agrees]
        counts[ids] += 1
        dirs[ids] |= 1 << orientation_bins(samples[ids], origin)
    return {'samples': len(samples), 'close_fraction': float((counts > 0).mean()),
            'multi_direction_fraction': float(((dirs & (dirs - 1)) != 0).mean())}


def route_poses(xy, bounds, offsets):
    center = bounds.mean(axis=0)
    return [[x, y, atan2(center[1] - y, center[0] - x) + yaw] for yaw in offsets for x, y in xy]
