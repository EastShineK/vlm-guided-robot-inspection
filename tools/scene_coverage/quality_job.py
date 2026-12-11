"""Run the residual-guided capture, fresh robot holdouts and controlled 3DGS refinement."""

import argparse
from pathlib import Path
import shutil
import sys
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rgbd_capture.rgbd_dataset_writer import atomic_json
from tools.inspection_evaluation.run_trial import configure_navigation
from tools.scene_coverage.dataset import load_manifest, read, save_manifest
from tools.scene_coverage.job import Job, RUN_NAME
from tools.target_verification.run_scene import run as run_scene


class QualityJob(Job):
    def __init__(self, session, source, survey, capture_from=None):
        super().__init__(session, survey)
        self.source = source
        self.capture_from = capture_from
        self.current_episode = None
        self.settings = read(session / 'settings.json')
        self.plan = read(session / 'quality_followup.json')

    def status(self, state, phase, **values):
        if self.capture_from:
            values['capture_from'] = str(self.capture_from)
        super().status(state, phase, source_session=str(self.source), episode_dir=self.current_episode, **values)

    def capture_route(self, name, arm, route, excluded=()):
        capture = self.session / name
        capture.mkdir()
        self.current_episode = name
        self.status('running', f'collecting {name} robot observations', requested=route['count'])
        config = dict(self.settings)
        config['holdout_stations'] = [station for episode in self.plan['evaluation_routes'] for station in episode['stations']]
        if self.capture_from and arm == 'holdout':
            config['holdout_candidate_spacing'] = [.60, .40]
        atomic_json(capture / 'episode_request.json', {
            'trial': {'public': {'initial_world_pose': route['initial_world_pose']}}, 'coverage': config,
            'arm': arm, 'stations': route['stations'], 'count': route['count'],
            'prior_sensor': str(self.source / 'capture/sensor'),
            'residual_map': str(self.session / 'diagnostics/residual_map.json'),
            'exclusion_sensors': [str(path) for path in excluded],
        })
        result = run_scene(capture, fixture=ROOT / 'tools/inspection_evaluation/warehouse_fixture.py',
                           episode=HERE / 'quality_episode.py', nav_config=configure_navigation(capture),
                           episode_timeout=5400, camera_overrides=config['camera'])
        path = capture / 'episode_result.json'
        if result and not path.exists():
            raise RuntimeError(f'Navigation stopped; inspect {capture / "episode.err.log"} and scene_job_error.txt')
        report = read(path)
        if report['state'] not in ('passed', 'review_required'):
            raise RuntimeError(f'Unexpected robot route result in {path}')
        return capture / 'sensor', report

    def collect_residual(self):
        stations = self.settings['fixed_and_candidate_stations'] + self.plan['revisit_stations']
        candidates = stations + [[x, y, yaw + offset] for x, y, yaw in stations
                                 for offset in self.settings['active_extra_yaw_rad']]
        return self.capture_route('capture', 'residual', {
            'initial_world_pose': self.settings['initial_world_pose'], 'count': self.settings['shots_per_route'],
            'stations': candidates,
        })

    def previous_captures(self):
        previous = read(self.capture_from / 'STATUS.json')['capture']
        sources = previous.get('sensor_sources')
        if sources is None:
            sources = {'residual': str(self.capture_from / 'capture/sensor'), 'evaluation': {}}
            for name, attempts in previous['evaluation'].items():
                sources['evaluation'][name] = [str(self.capture_from / f'{name}_test{f"_{i + 1}" if i else ""}' / 'sensor')
                                               for i in range(len(attempts))]
        for name, attempts in previous['evaluation'].items():
            for report, folder in zip(attempts, sources['evaluation'][name], strict=True):
                frames = load_manifest(Path(folder))
                if report['non_floor_contacts'] or len(frames) != report['captured'] or any(row['zone'] != 'holdout' for row in frames):
                    raise ValueError(f'Cannot reuse unverified evaluation frames from {folder}')
        return previous['residual'], previous['evaluation'], sources

    def collect_quality(self):
        if self.capture_from:
            residual_report, evaluation, sources = self.previous_captures()
            residual = Path(sources['residual'])
        else:
            residual, residual_report = self.collect_residual()
            evaluation = {}
            sources = {'residual': str(residual), 'evaluation': {}}
        reports = {'residual': residual_report, 'evaluation': evaluation, 'sensor_sources': sources}
        if residual_report['state'] != 'passed':
            return None, reports
        rows = load_manifest(residual)
        if (len(rows) != self.settings['shots_per_route'] or any(row['zone'] != 'residual' for row in rows)
                or residual_report['non_floor_contacts'] or residual_report['travel_m'] > self.settings['travel_limit_m']):
            raise ValueError('The residual route does not have the required robot observations')
        sensors = [residual, *(Path(folder) for folders in sources['evaluation'].values() for folder in folders)]
        recovery = read(self.session / 'holdout_recovery.json') if self.capture_from else {}
        complete = True
        for route in self.plan['evaluation_routes']:
            name = route['name']
            attempts = evaluation.setdefault(name, [])
            accepted_sources = sources['evaluation'].setdefault(name, [])
            count = route['count']
            missing = count - sum(report['captured'] for report in attempts)
            if missing < 0:
                raise ValueError(f'Too many saved {name} evaluation frames')
            stations = [*recovery.get(name, []), *route['stations']]
            for index in range(2):
                if missing == 0:
                    break
                suffix = f'_{index + 1}' if index else ''
                sensor, report = self.capture_route(f'{name}_test{suffix}', 'holdout',
                                                    {**route, 'count': missing, 'stations': stations}, sensors)
                sensors.append(sensor)
                attempts.append(report)
                accepted_sources.append(str(sensor))
                missing -= report['captured']
            complete &= missing == 0
        if not complete:
            return None, reports
        rows = [row for sensor in sensors for row in load_manifest(sensor)]
        merged = self.session / 'quality_sensor'
        save_manifest(merged, rows)
        atomic_json(self.session / 'capture_report.json', reports)
        return merged, reports

    def upload_quality(self, sensors):
        self.current_episode = None
        self.status('running', 'uploading the new robot views and verifying SHA-256')
        inputs = self.session / 'quality_observations.zip'
        with ZipFile(inputs, 'w', ZIP_DEFLATED, compresslevel=1) as bundle:
            bundle.write(sensors / 'sensor_manifest.json', 'sensor_manifest.json')
            for row in load_manifest(sensors):
                for key, name in (('rgb', 'rgb.png'), ('depth', 'depth.npy')):
                    bundle.write(row[key], f'frames/{row["id"]}/{name}')
        metadata = self.session / 'quality_protocol.zip'
        with ZipFile(metadata, 'w', ZIP_DEFLATED) as bundle:
            for file in ('settings.json', 'quality_followup.json', 'capture_report.json'):
                bundle.write(self.session / file, file)
            if self.capture_from:
                bundle.write(self.session / 'holdout_recovery.json', 'holdout_recovery.json')
        self.ssh(f'mkdir {self.remote}/quality_input')
        self.transfer(inputs, 'quality_input')
        self.transfer(metadata, '.')

    def run(self):
        try:
            self.await_survey()
            self.prepare_remote()
            source = self.remote_run(self.source)
            if self.capture_from:
                original = self.remote_run(self.capture_from)
                self.ssh(f'cp -a {original}/diagnostics {self.remote}/')
                shutil.copytree(self.capture_from / 'diagnostics', self.session / 'diagnostics')
            else:
                protocol = self.session / 'diagnosis_protocol.zip'
                with ZipFile(protocol, 'w', ZIP_DEFLATED) as bundle:
                    bundle.write(self.session / 'quality_followup.json', 'quality_followup.json')
                self.transfer(protocol, '.')
                self.fit('render_residuals', 'diagnostics', 'diagnostics', (source,),
                         report_name=None, comparison_name=None)
                self.download('diagnostics', self.session / 'diagnostics', '-r')
            sensors, report = self.collect_quality()
            if sensors is None:
                self.status('review_required', 'robot route did not meet the capture target', capture=report)
                return 2
            self.upload_quality(sensors)
            final = self.fit('quality_followup', 'quality_result', 'quality_smoke', (source,))
            self.status(final['state'], 'fresh independent evaluation report and comparisons downloaded', trainer=final)
            return 0 if final['state'] == 'passed' else 2
        except Exception as error:
            traceback.print_exc()
            self.status('failed', 'residual-guided workflow stopped', detail=str(error))
            return 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('--capture-from', type=Path)
    args = parser.parse_args()
    session, source = args.session.resolve(), args.source.resolve()
    for path in (session, source):
        if not RUN_NAME.fullmatch(path.name) or path.parent != ROOT / 'local_runs/scene_coverage':
            parser.error('Use a local scene-coverage run')
    if (session / 'STATUS.json').exists():
        parser.error('Use an unused run for the residual-guided experiment')
    previous = read(source / 'STATUS.json')
    if previous['state'] not in ('passed', 'review_required') or not previous.get('trainer'):
        parser.error('Expected a completed prior quality comparison')
    capture_from = args.capture_from.resolve() if args.capture_from else None
    plan = ROOT / 'configs/scene_coverage/quality_followup.json'
    if capture_from:
        if not RUN_NAME.fullmatch(capture_from.name) or capture_from.parent != source.parent or capture_from == session:
            parser.error('Expected a separate residual-guided run to resume')
        saved = read(capture_from / 'STATUS.json')
        if (saved['state'] != 'review_required' or not saved.get('capture')
                or Path(saved['source_session']).resolve() != source or saved['capture']['residual']['state'] != 'passed'):
            parser.error('Expected an incomplete evaluation run with a completed residual route')
        plan = capture_from / 'quality_followup.json'
        shutil.copyfile(ROOT / 'configs/scene_coverage/quality_holdout_recovery.json', session / 'holdout_recovery.json')
    shutil.copyfile(source / 'settings.json', session / 'settings.json')
    shutil.copyfile(plan, session / 'quality_followup.json')
    sys.exit(QualityJob(session, source, Path(previous['baseline_session']), capture_from).run())
