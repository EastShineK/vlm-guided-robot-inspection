"""Evaluate the color-only floor experiment and collect supplementary views when needed."""

import argparse
from pathlib import Path
import sys
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rgbd_capture.rgbd_dataset_writer import atomic_json
from tools.inspection_evaluation.run_trial import configure_navigation
from tools.scene_coverage.dataset import load_manifest, read, save_manifest
from tools.scene_coverage.floor_geometry import floor_poses
from tools.scene_coverage.job import Job, RUN_NAME
from tools.target_verification.run_scene import run as run_scene


class FloorJob(Job):
    def __init__(self, session, prior, sweep, density):
        super().__init__(session, Path(read(prior / 'STATUS.json')['baseline_session']))
        self.prior = prior
        self.sweep = sweep
        self.density = density
        self.training_args = tuple(self.remote_run(path) for path in (prior, sweep, density))
        self.options = read(session / 'floor_color.json')
        self.config = read(sweep / 'settings.json')
        self.current_episode = None
        aim = self.options['floor_aim_xy']
        self.validation_candidates = floor_poses(self.options['validation_sites'], aim,
                                                 self.options['validation_yaw_offsets'])
        self.retake_candidates = floor_poses(self.options['retake_sites'], aim, self.options['retake_yaw_offsets'])
        self.excluded = [sweep / 'quality_sensor', density / 'cart_sensor']

    def status(self, state, phase, **values):
        super().status(state, phase, episode_dir=self.current_episode, **values)

    def route(self, name, arm, stations, count, excluded):
        session = self.session / name
        session.mkdir()
        self.current_episode = name
        self.status('running', f'collecting {name} robot floor observations', requested=count)
        # Reserve representative test poses before selecting the retake shots.
        reserved = self.validation_candidates[:len(self.options['validation_sites'])]
        config = {**self.config, 'holdout_stations': reserved, 'holdout_candidate_spacing': [.58, .38],
                  'travel_limit_m': self.options['retake_travel_limit_m']}
        atomic_json(session / 'episode_request.json', {
            'trial': {'public': {'initial_world_pose': self.options['initial_world_pose']}}, 'coverage': config,
            'arm': arm, 'stations': stations, 'count': count, 'floor_focus': self.options['region'],
            'prior_sensor': str(self.prior / 'capture/sensor'),
            'residual_map': str(self.sweep / 'diagnostics/residual_map.json'),
            'exclusion_sensors': [str(path) for path in (*self.excluded, *excluded)],
        })
        exit_code = run_scene(session, fixture=ROOT / 'tools/inspection_evaluation/warehouse_fixture.py',
                              episode=HERE / 'quality_episode.py', nav_config=configure_navigation(session),
                              episode_timeout=4200, camera_overrides=config['camera'])
        report = session / 'episode_result.json'
        if exit_code and not report.exists():
            raise RuntimeError(f'Robot floor route failed. Inspect {session / "episode.err.log"} and scene_job_error.txt.')
        return session / 'sensor', read(report)

    def validation(self, round_name, excluded=()):
        accepted, reports = [], []
        missing = self.options['validation_count']
        for attempt in range(2):
            suffix = f'_{attempt + 1}' if attempt else ''
            sensor, report = self.route(f'{round_name}_test{suffix}', 'holdout', self.validation_candidates,
                                        missing, (*excluded, *accepted))
            accepted.append(sensor)
            reports.append(report)
            missing -= report['captured']
            if missing == 0:
                break
        if missing:
            return None, reports
        target = self.session / f'{round_name}_views'
        save_manifest(target, [row for folder in accepted for row in load_manifest(folder)])
        return target, reports

    def upload(self, sensor, destination):
        self.current_episode = None
        self.status('running', f'uploading and verifying {destination}')
        archive = self.session / f'{destination}.zip'
        with ZipFile(archive, 'w', ZIP_DEFLATED, compresslevel=1) as bundle:
            bundle.write(sensor / 'sensor_manifest.json', 'sensor_manifest.json')
            for row in load_manifest(sensor):
                for key, name in (('rgb', 'rgb.png'), ('depth', 'depth.npy')):
                    bundle.write(row[key], f'frames/{row["id"]}/{name}')
        self.ssh(f'mkdir {self.remote}/{destination}')
        self.transfer(archive, destination)
        self.ssh(f'test -s {self.remote}/{destination}/sensor_manifest.json')

    def run_stage(self, round_name, phase, started=False):
        self.current_episode = None
        stage = f'{round_name}_{phase}'
        return self.fit(f'floor_{stage}', stage, f'{round_name}_smoke', self.training_args, started=started,
                        report_name=f'{stage}_report.json', comparison_name=f'{round_name}_comparisons' if phase == 'score' else None)

    def finish_supplement(self, retake_sensor, supplement, retake, routes):
        if len(load_manifest(retake_sensor)) != retake['captured'] or len(load_manifest(supplement)) != self.options['validation_count']:
            raise ValueError('The supplementary manifests do not match the completed robot routes')
        self.upload(retake_sensor, 'floor_retake')
        self.upload(supplement, 'supplement_views')
        self.run_stage('supplement', 'fit')
        final = self.run_stage('supplement', 'score')
        self.status(final['state'], 'floor retake comparison downloaded', evaluation=final, retake=retake, routes=routes)
        return 0 if final['state'] == 'passed' else 2

    def resume_supplement(self, previous):
        self.status('running', 'reusing the completed floor retake and independent robot evaluation', resumed_from=str(previous))
        primary = read(previous / 'primary_score_report.json')
        retake = read(previous / 'floor_retake/episode_result.json')
        if not primary['retake_needed'] or retake['captured'] < 4 or retake['non_floor_contacts']:
            raise ValueError('The prior run does not have a completed, verified floor retake')
        supplement = previous / 'supplement_views'
        retake_sensor = previous / 'floor_retake/sensor'
        sources = {'primary_report': str(previous / 'primary_score_report.json'),
                   'retake_sensor': str(retake_sensor), 'evaluation_sensor': str(supplement)}
        atomic_json(self.session / 'recovery_sources.json', sources)
        upstream = self.remote_run(previous)
        self.ssh(f'cp -a {upstream}/primary_views {self.remote}/')
        reports = [read(path) for path in sorted(previous.glob('supplement_test*/episode_result.json'))]
        if sum(row['captured'] for row in reports) != self.options['validation_count'] or any(row['non_floor_contacts'] for row in reports):
            raise ValueError('The prior independent robot test routes are incomplete')
        return self.finish_supplement(retake_sensor, supplement, retake, reports)

    def run(self, resume=None):
        try:
            self.status('running', 'preparing the floor color experiment')
            self.prepare_remote()
            protocol = self.session / 'floor_protocol.zip'
            with ZipFile(protocol, 'w', ZIP_DEFLATED) as bundle:
                bundle.write(self.session / 'floor_color.json', 'floor_color.json')
            self.transfer(protocol, '.')
            if resume:
                return self.resume_supplement(resume)
            self.start_training('floor_primary_fit', self.training_args)
            primary, routes = self.validation('primary')
            self.run_stage('primary', 'fit', started=True)
            if primary is None:
                self.status('review_required', 'floor color fitting completed; fresh validation collection is incomplete', routes=routes)
                return 2
            self.upload(primary, 'primary_views')
            evaluation = self.run_stage('primary', 'score')
            if evaluation['state'] == 'passed' or not evaluation['retake_needed']:
                self.status(evaluation['state'], 'initial floor color comparison downloaded', evaluation=evaluation, routes=routes)
                return 0 if evaluation['state'] == 'passed' else 2

            retake_sensor, retake = self.route('floor_retake', 'residual', self.retake_candidates,
                                             self.options['retake_count'], (primary,))
            if retake['captured'] < 4:
                self.status('review_required', 'floor retake collected too few qualified RGB-D pairs', evaluation=evaluation, retake=retake)
                return 2
            supplement, extra_routes = self.validation('supplement', (primary, retake_sensor))
            if supplement is None:
                self.status('review_required', 'supplementary floor evaluation collection incomplete', evaluation=evaluation,
                            retake=retake, routes=extra_routes)
                return 2
            return self.finish_supplement(retake_sensor, supplement, retake, extra_routes)
        except Exception as error:
            traceback.print_exc()
            self.status('failed', 'floor color workflow stopped', detail=str(error))
            return 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('session', 'prior', 'sweep', 'density'):
        parser.add_argument(argument, type=Path)
    parser.add_argument('--resume-from', type=Path)
    options = parser.parse_args()
    runs = (options.session, options.prior, options.sweep, options.density)
    paths = [path.resolve() for path in runs]
    for path in paths:
        if not RUN_NAME.fullmatch(path.name) or path.parent != ROOT / 'local_runs/scene_coverage':
            parser.error('Expected scene-coverage run directories')
    if (paths[0] / 'STATUS.json').exists():
        parser.error('The floor workflow has already started')
    resume = options.resume_from.resolve() if options.resume_from else None
    if resume and (not RUN_NAME.fullmatch(resume.name) or resume.parent != paths[0].parent
                   or resume == paths[0] or read(resume / 'STATUS.json')['state'] != 'failed'):
        parser.error('Expected a separate failed floor color run to resume')
    sys.exit(FloorJob(*paths).run(resume))
