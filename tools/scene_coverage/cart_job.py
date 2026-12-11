"""Supplement weak cart viewpoints and compare ADC with and without the new images."""

import argparse
from pathlib import Path
import shutil
import sys
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rgbd_capture.rgbd_dataset_writer import atomic_json
from tools.inspection_evaluation.run_trial import configure_navigation
from tools.scene_coverage.cart_support import reference_points, route_poses, sensor_support
from tools.scene_coverage.dataset import load_manifest, read, save_manifest
from tools.scene_coverage.job import Job, RUN_NAME
from tools.target_verification.run_scene import run as run_scene


class CartJob(Job):
    def __init__(self, session, prior, sweep):
        super().__init__(session, Path(read(prior / 'STATUS.json')['baseline_session']))
        self.prior = prior
        self.sweep = sweep
        self.config = read(sweep / 'settings.json')
        self.cart = read(session / 'cart_supplement.json')
        self.diagnostic = sweep / 'diagnostics/residual_map.json'
        self.bounds = np.asarray(read(self.diagnostic)['cart_bounds_m'])
        self.scout = sweep / 'quality_sensor'
        self.current_episode = None
        self.reserved = [goal for route in self.cart['evaluation']
                         for goal in route_poses(route['xy'], self.bounds, (0., .38, -.38))]

    def status(self, state, phase, **values):
        super().status(state, phase, episode_dir=self.current_episode, **values)

    def capture_route(self, name, arm, start, stations, count, excluded):
        session = self.session / name
        session.mkdir()
        self.current_episode = name
        self.status('running', f'collecting {name} robot RGB-D views', requested=count)
        config = {**self.config, 'holdout_stations': self.reserved, 'holdout_candidate_spacing': [.55, .37],
                  'travel_limit_m': self.cart['travel_limit_m']}
        atomic_json(session / 'episode_request.json', {
            'trial': {'public': {'initial_world_pose': start}}, 'coverage': config,
            'arm': arm, 'stations': stations, 'count': count,
            'prior_sensor': str(self.prior / 'capture/sensor'), 'residual_map': str(self.diagnostic),
            'cart_focus': {'bounds': self.bounds.tolist(), 'scout': str(self.scout)},
            'exclusion_sensors': [str(path) for path in (self.scout, *excluded)],
        })
        result = run_scene(session, fixture=ROOT / 'tools/inspection_evaluation/warehouse_fixture.py',
                           episode=HERE / 'quality_episode.py', nav_config=configure_navigation(session),
                           episode_timeout=4000, camera_overrides=config['camera'])
        report = session / 'episode_result.json'
        if result and not report.exists():
            raise RuntimeError(f'Cart route failed. Inspect {session / "episode.err.log"}.')
        metrics = read(report)
        if metrics['non_floor_contacts']:
            raise RuntimeError('Cart route contains contact with non-floor geometry')
        return session / 'sensor', metrics

    def upload(self, sensors):
        self.current_episode = None
        self.status('running', 'transferring additional cart observations and new test images')
        archive = self.session / 'cart_observations.zip'
        with ZipFile(archive, 'w', ZIP_DEFLATED, compresslevel=1) as bundle:
            bundle.write(sensors / 'sensor_manifest.json', 'sensor_manifest.json')
            for row in load_manifest(sensors):
                for key, filename in (('rgb', 'rgb.png'), ('depth', 'depth.npy')):
                    bundle.write(row[key], f'frames/{row["id"]}/{filename}')
        self.ssh(f'mkdir {self.remote}/cart_input')
        self.transfer(archive, 'cart_input')

    def run(self):
        try:
            self.status('running', 'preparing the controlled density comparison')
            self.prepare_remote()
            args = (self.remote_run(self.prior), self.remote_run(self.sweep))
            self.start_training('adc_compare', args)
            self.status('running', 'checking cart support while the controlled ADC comparison runs')
            main = load_manifest(self.prior / 'capture/sensor')
            scout = load_manifest(self.scout)
            training = [row for row in main + scout if row['zone'] in ('baseline', 'residual')]
            reference = reference_points([row for row in scout if row['zone'] == 'holdout'], self.bounds)
            before = {name: sensor_support(points, training) for name, points in reference.items()}
            limits = self.cart
            needs_views = (before['all']['close_fraction'] < limits['close_fraction']
                           or before['all']['multi_direction_fraction'] < limits['multi_direction_fraction']
                           or before['south']['multi_direction_fraction'] < limits['south_multi_direction_fraction'])
            evidence = {'before': before, 'capture_needed': needs_views, 'routes': {}}
            atomic_json(self.session / 'cart_coverage.json', evidence)
            sensors, incomplete = [], False
            if needs_views:
                training_poses = route_poses(self.cart['training_xy'], self.bounds, (0., -.42, .42))
                extra, result = self.capture_route('capture', 'residual', self.cart['training_start'], training_poses,
                                                   self.cart['max_training_views'], ())
                evidence['routes']['training'] = result
                added = load_manifest(extra)
                evidence['after'] = {name: sensor_support(points, training + added) for name, points in reference.items()}
                sensors.append(extra)
                incomplete = len(added) < self.cart['min_training_views'] or result['travel_m'] > limits['travel_limit_m']
                for name in self.cart['evaluation'] if not incomplete else ():
                    candidates = route_poses(name['xy'], self.bounds, (0., .38, -.38))
                    missing = 2
                    visits = []
                    for attempt in range(2):
                        suffix = f'_{attempt + 1}' if attempt else ''
                        sensor, report = self.capture_route(f'{name["name"]}_test{suffix}', 'holdout', name['start'],
                                                            candidates, missing, sensors)
                        sensors.append(sensor)
                        visits.append(report)
                        missing -= report['captured']
                        if missing == 0:
                            break
                    evidence['routes'][name['name']] = visits
                    incomplete |= missing != 0
                atomic_json(self.session / 'cart_coverage.json', evidence)

            self.current_episode = None
            density = self.fit('adc_compare', 'density_result', 'density_smoke', args, started=True,
                               report_name='adc_report.json', comparison_name='adc_comparisons')
            if not needs_views or incomplete:
                self.status('review_required' if incomplete else 'passed',
                            'ADC comparison completed; cart collection incomplete' if incomplete else 'ADC comparison completed',
                            adc=density, cart=evidence)
                return 2 if incomplete else 0
            merged = self.session / 'cart_sensor'
            save_manifest(merged, [row for sensor in sensors for row in load_manifest(sensor)])
            self.upload(merged)
            result = self.fit('adc_cart', 'cart_result', 'cart_smoke', args)
            self.status(result['state'], 'ADC and additional cart image comparisons downloaded', adc=density, cart=evidence)
            return 0 if result['state'] == 'passed' else 2
        except Exception as error:
            traceback.print_exc()
            self.status('failed', 'ADC/cart workflow stopped', detail=str(error))
            return 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('sweep', type=Path)
    options = parser.parse_args()
    session, prior, sweep = (path.resolve() for path in (options.session, options.prior, options.sweep))
    for path in (session, prior, sweep):
        if not RUN_NAME.fullmatch(path.name) or path.parent != ROOT / 'local_runs/scene_coverage':
            parser.error('Expected scene-coverage run directories')
    if (session / 'STATUS.json').exists():
        parser.error('The cart/ADC monitor has already started')
    shutil.copyfile(ROOT / 'configs/scene_coverage/cart_supplement.json', session / 'cart_supplement.json')
    sys.exit(CartJob(session, prior, sweep).run())
