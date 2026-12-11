"""Drive one residual-guided route or one independent validation route."""

import argparse
from pathlib import Path
import sys

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor

from rgbd_capture.rgbd_capture_node import preflight

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from server.target_verification.protocol import write_json
from tools.active_reobservation.warehouse_suite import RgbdObserver
from tools.inspection_evaluation.episode import Episode
from tools.scene_coverage.cart_support import cart_mask
from tools.scene_coverage.coverage import Coverage, camera_at, near_pose, points
from tools.scene_coverage.dataset import load_manifest, observation, read, save_manifest
from tools.scene_coverage.episode import Survey, start_error
from tools.scene_coverage.floor_geometry import floor_pixels, on_floor


class CartSurvey(Survey):
    def __init__(self, robot, session, config, baseline, bounds):
        super().__init__(robot, session, config, baseline, reuse_baseline=True, integrate_baseline=False)
        self.cart_bounds = bounds

    def capture(self, arm, index):
        frame, depth, pose = super().capture(arm, index)
        if frame is not None:
            xyz, _, _, _ = points(depth, pose, frame['intrinsics'], 12, 3.5)
            if np.count_nonzero(cart_mask(xyz, self.cart_bounds)) < 8:
                return None, depth, pose
        return frame, depth, pose


class FloorSurvey(Survey):
    def __init__(self, robot, session, config, baseline, region):
        super().__init__(robot, session, config, baseline, reuse_baseline=True, integrate_baseline=False)
        self.region = region

    def capture(self, arm, index):
        frame, depth, pose = super().capture(arm, index)
        if frame is not None:
            y, _ = floor_pixels(depth, pose, frame['intrinsics'], self.region, stride=12)
            if len(y) < 130:
                return None, depth, pose
        return frame, depth, pose


def collect(session, request, robot):
    config = request['coverage']
    arm = request['arm']
    previous = load_manifest(Path(request['prior_sensor']))
    baseline = [row for row in previous if row['zone'] == 'baseline']
    cart_focus = request.get('cart_focus')
    floor_focus = request.get('floor_focus')
    if floor_focus:
        survey = FloorSurvey(robot, session, config, baseline, floor_focus)
    elif cart_focus:
        bounds = np.asarray(cart_focus['bounds'])
        # Reserve the west and north evaluation approaches while leaving a southeast training route.
        config = {**config, 'holdout_stations': [pose for pose in config['holdout_stations']
                                               if pose[0] < bounds[0, 0] - .40 or pose[1] > bounds[1, 1]]}
        survey = CartSurvey(robot, session, config, baseline, bounds)
    else:
        survey = Survey(robot, session, config, baseline, reuse_baseline=True, integrate_baseline=arm == 'residual')
    initial = survey.align()
    desired = request['trial']['public']['initial_world_pose']
    error, yaw_error = start_error(camera_at(desired, np.eye(4)), initial)
    if error > .12 or yaw_error > .12:
        raise RuntimeError(f'Robot did not start at the frozen pose: {error:.3f} m, {yaw_error:.3f} rad')

    residuals = read(Path(request['residual_map']))
    stations = request['stations']
    if floor_focus and arm == 'residual':
        models = survey.initial
        survey.refreshed = Coverage()
        scouts = [row for folder in request['exclusion_sensors'] for row in load_manifest(Path(folder))]
        for frame in scouts:
            if frame['zone'] == 'residual':
                models.integrate(*observation(frame))
        keys = list(models.surfaces)
        centers = (np.asarray(keys) + .5) * models.size
        keep = on_floor(centers, {**floor_focus, 'z_tolerance_m': .12})
        survey.priorities = {key: (1.0 if models.surfaces[key].strong else 2.2)
                             for key, tracked in zip(keys, keep) if tracked}
        if not survey.priorities:
            raise ValueError('Could not register floor priorities from previous robot depth')
        prior_poses = [*previous, *scouts]
    elif cart_focus and arm == 'residual':
        models = survey.initial
        survey.refreshed = Coverage()
        scout = load_manifest(Path(cart_focus['scout']))
        for frame in scout:
            if frame['zone'] == 'residual':
                models.integrate(*observation(frame))
        keys = list(models.surfaces)
        centers = (np.asarray(keys) + .5) * models.size
        keep = cart_mask(centers, survey.cart_bounds)
        survey.priorities = {key: (1.1 if models.surfaces[key].strong else 2.4)
                             for key, tracked in zip(keys, keep) if tracked}
        if not survey.priorities:
            raise ValueError('Could not find the cart in prior robot RGB-D')
        prior_poses = [*previous, *scout]
    elif arm == 'residual':
        if residuals['voxel_m'] != survey.initial.size or len(residuals['cells']) < 100:
            raise ValueError('The diagnostic surface map is incomplete or misregistered')
        survey.priorities = {tuple(row[:3]): row[3] for row in residuals['cells']}
        survey.refreshed = Coverage()
        models = survey.initial
        prior_poses = [row for row in previous if row['zone'] in ('baseline', 'holdout')]
    else:
        models = None
        prior_poses = list(previous)
        for folder in request['exclusion_sensors']:
            prior_poses.extend(load_manifest(Path(folder)))
        if session.name.startswith('north_test'):
            # Use the known 3D cart position to stratify fresh evaluation views.
            center = np.asarray(residuals['cart_bounds_m']).mean(axis=0)

            def cart_framing(station):
                pose = camera_at(station, survey.mount)
                ray = center - pose[:3, 3]
                return float((ray @ pose[:3, 2]) / max(.001, np.linalg.norm(ray)))

            stations = sorted(stations, key=cart_framing, reverse=True)
    poses = [np.asarray(row['T_world_camera']) for row in prior_poses]
    rows, result = survey.collect(arm, stations, request['count'], models, poses)
    accepted_poses = [np.asarray(row['T_world_camera']) for row in rows]
    if any(near_pose(pose, other) for i, pose in enumerate(accepted_poses)
           for other in (*poses, *accepted_poses[:i])):
        raise ValueError('A saved robot viewpoint duplicates an excluded pose')
    save_manifest(session / 'sensor', rows)
    write_json(session / 'episode_result.json', {'state': 'passed' if len(rows) == request['count'] else 'review_required',
               'arm': arm, 'start_error_m': error, 'start_yaw_error_rad': yaw_error, 'non_floor_contacts': 0, **result})


def run(session):
    request = read(session / 'episode_request.json')
    rclpy.init(args=[])
    executor = SingleThreadedExecutor()
    observer = None
    try:
        preflight(session / 'navigation_health.json')
        observer = RgbdObserver(read(session / 'camera_config.json'))
        executor.add_node(observer)
        robot = Episode(session, {'public': {'id': request['arm'], 'split': 'evaluation', 'category': 'coverage'},
                                 'method': 'current_view', 'policy': {'max_reobservations': 1}}, {}, observer, executor)
        collect(session, request, robot)
    finally:
        if observer is not None:
            executor.remove_node(observer)
            observer.destroy_node()
        executor.shutdown()
        rclpy.try_shutdown()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    run(parser.parse_args().session)
