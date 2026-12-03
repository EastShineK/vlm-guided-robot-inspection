"""Rigid transforms and motion checks in metre units."""

import math

import numpy as np


def matrix_from_transform(transform):
    p, q = transform.translation, transform.rotation
    xyzw = np.array([q.x, q.y, q.z, q.w], dtype=float)
    norm = np.linalg.norm(xyzw)
    translation = np.array([p.x, p.y, p.z], dtype=float)
    if not math.isfinite(norm) or norm < 1e-10 or not np.isfinite(translation).all():
        raise ValueError("Non-finite translation or invalid quaternion")
    x, y, z, w = xyzw / norm
    matrix = np.eye(4)
    matrix[:3, :3] = (
        (1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)),
        (2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)),
        (2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)),
    )
    matrix[:3, 3] = translation
    return matrix


def is_rigid(matrix, tolerance=1e-5):
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return False
    rotation = matrix[:3, :3]
    return (np.allclose(matrix[3], (0, 0, 0, 1), atol=tolerance)
            and np.allclose(rotation.T @ rotation, np.eye(3), atol=tolerance)
            and abs(np.linalg.det(rotation) - 1) <= tolerance)


def pose_delta(first, second):
    translation = float(np.linalg.norm(first[:3, 3] - second[:3, 3]))
    trace = np.trace(first[:3, :3].T @ second[:3, :3])
    angle = math.degrees(math.acos(float(np.clip((trace - 1) / 2, -1, 1))))
    return translation, angle


def body_from_camera(world_from_body, world_from_camera):
    return np.linalg.solve(world_from_body, world_from_camera)
