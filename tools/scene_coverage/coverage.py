"""Track robot-visible surfaces and score potential new RGB-D views in metric space."""

from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np


def camera_at(base_pose, mount):
    x, y, yaw = base_pose
    c, s = cos(yaw), sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1]]) @ mount


def orientation_bins(xyz, camera_center):
    delta = camera_center - xyz
    azimuth = np.floor((np.arctan2(delta[:, 1], delta[:, 0]) + pi) / (pi / 4)).astype(int) % 8
    steep = delta[:, 2] > .25 * np.linalg.norm(delta[:, :2], axis=1)
    return azimuth + 8 * steep


def points(depth, pose, k, stride, max_depth):
    yy, xx = np.mgrid[:depth.shape[0]:stride, :depth.shape[1]:stride]
    z = depth[yy, xx]
    valid = np.isfinite(z) & (z >= .12) & (z <= max_depth)
    x, y, z = xx[valid], yy[valid], z[valid]
    optical = np.column_stack(((x - k['cx']) * z / k['fx'], (y - k['cy']) * z / k['fy'], z))
    return optical @ pose[:3, :3].T + pose[:3, 3], z, yy[valid], xx[valid]


@dataclass
class Surface:
    views: int = 0
    directions: int = 0
    nearest_m: float = float('inf')

    @property
    def strong(self):
        return self.views >= 2 and self.directions.bit_count() >= 2 and self.nearest_m <= 3.5


class Coverage:
    def __init__(self, size=.16, stride=16, max_depth=12.):
        self.size = size
        self.stride = stride
        self.max_depth = max_depth
        self.surfaces = {}
        self.free = set()
        self.frontiers = set()

    def keys(self, xyz):
        return np.floor(xyz / self.size).astype(np.int32)

    def integrate(self, depth, pose, k):
        xyz, z, yy, xx = points(depth, pose, k, self.stride, self.max_depth)
        keys, first = np.unique(self.keys(xyz), axis=0, return_index=True)
        origin = pose[:3, 3]
        directions = orientation_bins(xyz[first], origin)
        for key, direction, distance in zip(map(tuple, keys), directions, z[first]):
            hit = self.surfaces.setdefault(key, Surface())
            hit.views += 1
            hit.directions |= 1 << int(direction)
            hit.nearest_m = min(hit.nearest_m, float(distance))

        # Free-space samples confirm open rays, while depth edges only suggest hidden surfaces.
        rays = xyz - origin
        keep = z > .7
        for fraction in (.35, .6, .83):
            clear = self.keys(origin + rays[keep][::4] * fraction)
            self.free.update(map(tuple, np.unique(clear, axis=0)))
        right = depth[yy, np.minimum(xx + self.stride, depth.shape[1] - 1)]
        below = depth[np.minimum(yy + self.stride, depth.shape[0] - 1), xx]
        edges = ((np.isfinite(right) & (right > z + .55)) | (np.isfinite(below) & (below > z + .55)))
        shadow = xyz[edges] + rays[edges] * (.48 / z[edges, None])
        self.frontiers.update(map(tuple, np.unique(self.keys(shadow), axis=0)))

    def stats(self):
        strong = sum(surface.strong for surface in self.surfaces.values())
        return {'observed': len(self.surfaces), 'strong': strong, 'weak': len(self.surfaces) - strong,
                'unresolved_frontier_hypotheses': len(self.frontiers - self.free - self.surfaces.keys())}

    def snapshot(self, priorities=None, refreshed=None):
        known = list(self.surfaces)
        if priorities:
            known += sorted(priorities.keys() - self.surfaces.keys())
        tentative = sorted(self.frontiers - self.free - set(known))
        xyz = (np.asarray(known + tentative, dtype=float).reshape(-1, 3) + .5) * self.size
        observations = [self.surfaces.get(key) for key in known]
        bins = np.array([hit.directions if hit else 0 for hit in observations] + [0] * len(tentative))
        strengths = np.array([float(hit is None or not hit.strong) for hit in observations] + [.3] * len(tentative))
        if priorities:
            strengths *= .35
            for index, key in enumerate(known):
                priority = priorities.get(key, 0.)
                hit = refreshed.surfaces.get(key)
                if hit and hit.nearest_m <= 3.5:
                    priority *= .48 ** hit.directions.bit_count()
                strengths[index] += 4. * priority
        return xyz, bins.astype(np.int32), strengths, len(known)

    def assess(self, depth, pose, k):
        xyz, _, _, _ = points(depth, pose, k, self.stride, self.max_depth)
        samples = np.unique(self.keys(xyz), axis=0)
        hits = [self.surfaces.get(tuple(key)) for key in samples]
        return {'test_surface_voxels': len(hits), 'observed': sum(x is not None for x in hits),
                'strong': sum(x.strong for x in hits if x is not None)}


def predicted_gain(snapshot, pose, k, pixel_bin=32, near_limit_m=6.):
    xyz, bins, weights, n_known = snapshot
    q = (xyz - pose[:3, 3]) @ pose[:3, :3]
    ids = np.flatnonzero((q[:, 2] > .25) & (q[:, 2] < 12.))
    if not len(ids):
        return 0.
    x, y, z = q[ids].T
    u, v = k['fx'] * x / z + k['cx'], k['fy'] * y / z + k['cy']
    inside = (u >= 12) & (u < k['width'] - 12) & (v >= 12) & (v < k['height'] - 12)
    ids, z = ids[inside], z[inside]
    columns = (k['width'] + pixel_bin - 1) // pixel_bin
    rows = (k['height'] + pixel_bin - 1) // pixel_bin
    cell = (v[inside] // pixel_bin).astype(int) * columns + (u[inside] // pixel_bin).astype(int)
    nearest = np.full(columns * rows, np.inf)
    known = ids < n_known
    np.minimum.at(nearest, cell[known], z[known])
    visible = (z <= nearest[cell] + .24) & (z <= near_limit_m)
    ids, z = ids[visible], z[visible]
    novel = (bins[ids] & (1 << orientation_bins(xyz[ids], pose[:3, 3]))) == 0
    return float(np.sum(weights[ids] * np.where(novel, 1., .3) / (1. + z / 3.)))


def near_pose(a, b, distance=.45, angle_rad=.28):
    facing = float(a[:3, 2] @ b[:3, 2])
    return np.linalg.norm(a[:3, 3] - b[:3, 3]) < distance and facing > cos(angle_rad)
