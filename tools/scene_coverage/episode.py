"""Compare fixed and next-best-view robot surveys with an independent robot test route."""

import argparse
from collections import Counter
from copy import deepcopy
from math import acos, atan2
from pathlib import Path
import sys

import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor

from rgbd_capture.rgbd_capture_node import preflight

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from server.inspection_evaluation.protocol import non_floor_contacts
from server.target_verification.protocol import write_json
from tools.active_reobservation.warehouse_suite import RgbdObserver
from tools.inspection_evaluation.episode import CARTER_FOOTPRINT, Episode
from tools.scene_coverage.coverage import Coverage, camera_at, near_pose, predicted_gain
from tools.scene_coverage.dataset import arrived_frame, load_manifest, observation, read, save_manifest, survey_frames


def start_error(reference, actual):
    shift = float(np.linalg.norm(reference[:2, 3] - actual[:2, 3]))
    rotation = acos(float(np.clip(reference[:3, 0] @ actual[:3, 0], -1., 1.)))
    return shift, rotation


class Survey:
    def __init__(self, robot, session, settings, frames, *, reuse_baseline=False, integrate_baseline=True):
        self.robot = robot
        self.session = session
        self.config = settings
        self.mount = np.asarray(read(session / 'scene_ready.json')['T_base_camera'])
        self.held = [camera_at(pose, self.mount) for pose in settings['holdout_stations']]
        self.markings = read(session / 'floor_markings.json')
        self.contacts_at_start = Counter(robot.fixture('contacts')['contacts'])
        self.navigation = []
        self.camera = None
        self.capture_prefix = f'{session.parent.name}_{session.name}_' if reuse_baseline else ''
        self.priorities, self.refreshed = None, None
        self.captures = session / 'observations'
        self.captures.mkdir()
        self.baseline = frames if reuse_baseline else [
            row for row in frames if not self.reserved(np.asarray(row['T_world_camera']))]
        self.excluded = len(frames) - len(self.baseline)
        if len(self.baseline) < 240:
            raise RuntimeError('Insufficient independent baseline robot observations')
        self.k = self.baseline[0]['intrinsics']
        self.initial = Coverage()
        if integrate_baseline:
            robot.progress('integrating baseline optical depth', frames=len(self.baseline))
            for frame in self.baseline:
                self.initial.integrate(*observation(frame))

    def reserved(self, camera):
        return any(near_pose(camera, holdout, distance=.60, angle_rad=.38) for holdout in self.held)

    def checked_contacts(self):
        contacts = Counter(self.robot.fixture('contacts')['contacts']) - self.contacts_at_start
        invalid = non_floor_contacts(contacts, self.markings)
        if invalid:
            raise RuntimeError(f'Non-floor robot contacts: {invalid}')

    def goal(self, station):
        x, y = self.transform.xy_to_map(*station[:2])
        return {'frame_id': 'map', 'x_m': x, 'y_m': y, 'yaw_rad': station[2] - self.transform.yaw_rad}

    def follow(self, goal, label, plan, **extra):
        self.robot.progress('driving to a candidate' if label != 'anchor' else 'returning to the common start',
                            arm=label, goal=goal, **extra)
        driven = self.robot.drive(goal, timeout=self.config['nav_timeout_sec'])
        self.navigation.append({'arm': label, 'plan': plan, **extra, **driven})
        write_json(self.session / 'navigation.json', self.navigation)
        self.checked_contacts()
        return driven['status'] == 'succeeded', driven['feedback_path_length_m']

    def capture(self, arm, index):
        name = f'{self.capture_prefix}{arm}_{index:03}'
        self.robot.progress('capturing live synchronized RGB-D', arm=arm, index=index)
        folder, _, depth, pose, metadata = self.robot.capture_rgbd(self.captures / name)
        self.checked_contacts()
        self.camera = pose
        if np.mean(np.isfinite(depth) & (depth >= .12) & (depth < 24.)) < .30:
            return None, depth, pose
        return arrived_frame(folder, metadata, name, arm), depth, pose

    def align(self):
        alignment, self.transform = self.robot.align()
        base = np.asarray(alignment['world_from_base'])
        self.camera = base @ self.mount
        return base

    def return_to_start(self, reference):
        x, y = reference[:2, 3]
        yaw = atan2(reference[1, 0], reference[0, 0])
        shift, rotation = start_error(reference, self.align())
        for attempt in range(3):
            if shift <= .35 and rotation <= .40:
                return shift, rotation
            goal = self.goal((x, y, yaw))
            plan = self.robot.planner.compute(goal)
            if plan['status'] == 'reachable':
                self.follow(goal, 'anchor', plan, attempt=attempt + 1)
            shift, rotation = start_error(reference, self.align())
        if shift <= .35 and rotation <= .40:
            return shift, rotation
        raise RuntimeError(f'Route start drift exceeds tolerance: {shift:.2f} m, {rotation:.2f} rad')

    def shortlist(self, arm, remaining, coverage, costmap, duplicates):
        candidate_rows = []
        adaptive = coverage is not None and arm in ('active', 'residual')
        snapshot = coverage.snapshot(self.priorities, self.refreshed) if adaptive else None
        spacing = self.config.get('holdout_candidate_spacing', (.45, .28)) if arm == 'holdout' else (.45, .28)
        for index, station in remaining.items():
            pose = camera_at(station, self.mount)
            goal = self.goal(station)
            position = goal['x_m'], goal['y_m']
            if (not costmap.footprint_free(position, goal['yaw_rad'], CARTER_FOOTPRINT)
                    or (arm != 'holdout' and self.reserved(pose))
                    or any(near_pose(pose, previous, *spacing) for previous in duplicates)):
                continue
            if not adaptive:
                candidate_rows.append((index, goal, 0., 0.))
                continue
            gain = predicted_gain(snapshot, pose, self.k)
            direct = np.linalg.norm(self.camera[:2, 3] - pose[:2, 3])
            candidate_rows.append((index, goal, gain, gain / (1. + .35 * direct)))
        if adaptive:
            candidate_rows.sort(key=lambda row: -row[3])
        return candidate_rows

    def choose(self, arm, remaining, coverage, max_distance, duplicates):
        candidates = self.shortlist(arm, remaining, coverage, self.robot.planner.snapshot(), duplicates)
        checked, best = [], None
        for index, goal, gain, heuristic in candidates:
            if best is not None and heuristic <= best[0]:
                break
            plan = self.robot.planner.compute(goal)
            checked.append({'index': index, 'predicted_gain': gain, 'goal': goal, 'plan': plan})
            if plan['status'] != 'reachable' or plan['length_m'] > max_distance:
                continue
            score = gain / (1. + .35 * plan['length_m'])
            if best is None or score > best[0]:
                best = score, index, goal, plan, gain
            if arm not in ('active', 'residual') or len(checked) >= 8:
                break
        return best, checked

    def collect(self, arm, stations, count, coverage=None, training=()):
        remaining = dict(enumerate(stations))
        accepted, decisions = [], []
        travelled, attempts = 0., 0
        path_limit = self.config['travel_limit_m'] if arm != 'holdout' else float('inf')
        while len(accepted) < count and remaining and travelled <= path_limit:
            self.align()
            duplicates = (*training, *[np.asarray(row['T_world_camera']) for row in accepted])
            best, checked = self.choose(arm, remaining, coverage, path_limit - travelled, duplicates)
            decision = {'checked': checked, 'selected': best[1] if best else None}
            decisions.append(decision)
            if best is None:
                break
            _, index, goal, plan, gain = best
            del remaining[index]
            attempts += 1
            success, distance = self.follow(goal, arm, plan, attempt=attempts, captured_so_far=len(accepted),
                                            predicted_gain=gain)
            travelled += distance
            if not success or travelled > path_limit:
                continue
            frame, depth, pose = self.capture(arm, attempts)
            if frame is None:
                decision['observation'] = 'insufficient valid depth'
                continue
            if any(near_pose(pose, previous) for previous in duplicates):
                decision['observation'] = 'repeated actual camera pose'
                continue
            if arm != 'holdout' and self.reserved(pose):
                decision['observation'] = 'approached an independent test station'
                continue
            accepted.append(frame)
            if coverage is not None:
                before = coverage.stats()
                coverage.integrate(depth, pose, frame['intrinsics'])
                if self.refreshed is not None:
                    self.refreshed.integrate(depth, pose, frame['intrinsics'])
                after = coverage.stats()
                decision['actual_gain'] = {key: after[key] - before[key] for key in ('observed', 'strong')}
            decision['frame'] = frame['id']
            write_json(self.session / f'{arm}_decisions.json', decisions)
        write_json(self.session / f'{arm}_decisions.json', decisions)
        return accepted, {'captured': len(accepted), 'travel_m': travelled, 'attempts': attempts,
                          'remaining_candidates': len(remaining), 'coverage': coverage.stats() if coverage else None}


def run(session):
    request = read(session / 'episode_request.json')
    config = request['coverage']
    rclpy.init(args=[])
    executor = SingleThreadedExecutor()
    observer = None
    try:
        preflight(session / 'navigation_health.json')
        observer = RgbdObserver(read(session / 'camera_config.json'))
        executor.add_node(observer)
        robot = Episode(session, {'public': {'id': 'scene_coverage', 'split': 'evaluation', 'category': 'coverage'},
                                 'method': 'current_view', 'policy': {'max_reobservations': 1}}, {}, observer, executor)
        if 'resume_capture' in request:
            recover_holdout(robot, session, config, Path(request['resume_capture']), request['recovery_stations'])
            return
        survey = Survey(robot, session, config, list(survey_frames(Path(request['survey']))))
        fixed_model, active_model = deepcopy(survey.initial), deepcopy(survey.initial)
        stations = config['fixed_and_candidate_stations']
        active_stations = stations + [[x, y, yaw + offset] for x, y, yaw in stations
                                      for offset in config['active_extra_yaw_rad']]
        baseline_poses = [np.asarray(row['T_world_camera']) for row in survey.baseline]
        start_fixed = survey.align()
        fixed, fixed_result = survey.collect('fixed', stations, config['shots_per_route'], fixed_model, baseline_poses)
        drift, yaw_drift = survey.return_to_start(start_fixed)
        active, active_result = survey.collect('active', active_stations, config['shots_per_route'], active_model,
                                              baseline_poses)
        training = survey.baseline + fixed + active
        holdouts, test_result = survey.collect('holdout', config['holdout_stations'], config['min_holdout_views'],
                                              training=[np.asarray(row['T_world_camera']) for row in training])
        views = {'baseline': survey.initial, 'fixed': fixed_model, 'active': active_model}
        save_manifest(session / 'sensor', training + holdouts)
        complete = (len(fixed) == len(active) == config['shots_per_route']
                    and len(holdouts) == config['min_holdout_views'])
        write_json(session / 'episode_result.json', {'state': 'passed' if complete else 'review_required',
                   'baseline_frames': len(survey.baseline), 'baseline_reserved_discarded': survey.excluded,
                   'baseline_coverage': survey.initial.stats(), 'fixed': fixed_result, 'active': active_result,
                   'holdout': test_result, 'test_coverage': test_coverage(views, holdouts), 'start_drift_m': drift,
                   'start_yaw_drift_rad': yaw_drift, 'non_floor_contacts': 0})
    finally:
        if observer is not None:
            executor.remove_node(observer)
            observer.destroy_node()
        executor.shutdown()
        rclpy.try_shutdown()


def test_coverage(models, holdouts):
    result = {key: [] for key in models}
    for row in holdouts:
        frame = observation(row)
        for key, coverage in models.items():
            result[key].append(coverage.assess(*frame))
    return result


def recover_holdout(robot, session, config, previous, stations):
    prior_report = read(previous / 'episode_result.json')
    frames = load_manifest(previous / 'sensor')
    groups = {key: [row for row in frames if row['zone'] == key] for key in ('baseline', 'fixed', 'active', 'holdout')}
    old_holdouts = groups['holdout']
    missing = config['min_holdout_views'] - len(old_holdouts)
    if (prior_report['state'] != 'review_required' or prior_report['non_floor_contacts'] != 0 or missing < 1
            or len(groups['baseline']) != prior_report['baseline_frames']
            or len(old_holdouts) != prior_report['holdout']['captured']
            or any(len(groups[arm]) != config['shots_per_route'] or len(groups[arm]) != prior_report[arm]['captured']
                   for arm in ('fixed', 'active'))):
        raise ValueError('Recovery requires complete collision-free comparison routes and incomplete holdouts')
    survey = Survey(robot, session, config, groups['baseline'], reuse_baseline=True)
    new_holdouts, extra = survey.collect('holdout', stations, missing,
                                        training=[np.asarray(row['T_world_camera']) for row in frames])
    models = {'baseline': survey.initial}
    for arm in ('fixed', 'active'):
        models[arm] = deepcopy(survey.initial)
        for row in groups[arm]:
            models[arm].integrate(*observation(row))
    holdouts = [*old_holdouts, *new_holdouts]
    save_manifest(session / 'sensor', [*frames, *new_holdouts])
    totals = {**extra, 'captured': len(holdouts),
              'travel_m': prior_report['holdout']['travel_m'] + extra['travel_m'],
              'attempts': prior_report['holdout']['attempts'] + extra['attempts']}
    write_json(session / 'episode_result.json', {**prior_report,
               'state': 'passed' if len(new_holdouts) == missing else 'review_required',
               'holdout': totals, 'holdout_recovery': {'previous_capture': str(previous), **extra},
               'test_coverage': test_coverage(models, holdouts)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    run(parser.parse_args().session)
