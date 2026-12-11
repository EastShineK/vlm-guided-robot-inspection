"""Continue from a high-resolution robot survey through navigation, transfer and 3DGS scoring."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from rgbd_capture.rgbd_dataset_writer import atomic_json
from tools.inspection_evaluation.run_trial import configure_navigation
from tools.scene_coverage.dataset import read
from tools.target_verification.run_scene import run as run_scene
from tools.twin_update.remote import SSH_OPTIONS, Server


RUN_NAME = re.compile(r'run_\d{8}_\d{6}_\d{3}')


def retry_file(path):
    for _ in range(15):
        if path.is_file():
            try:
                return read(path)
            except PermissionError:
                pass
        time.sleep(.15)
    return {}


class Job:
    def __init__(self, session, survey, resume=None):
        self.session = session
        self.survey = survey
        self.resume = resume
        self.server = Server(session.name, 'scene_coverage', require_base=False)
        self.remote = self.server.run

    def ssh(self, command, *, timeout=150, check=True):
        return subprocess.run(['ssh', *SSH_OPTIONS, self.server.host, command], text=True, encoding='utf-8',
                              capture_output=True, timeout=timeout, check=check)

    def remote_run(self, session):
        if not RUN_NAME.fullmatch(session.name):
            raise ValueError(f'Invalid scene coverage run ID: {session.name}')
        return f'{self.server.runs}/{session.name}'

    def download(self, relative, target, *options):
        self.server.copy(f'{self.server.host}:{self.remote}/{relative}', target, *options, timeout=5400)

    def status(self, state, phase, **values):
        payload = {'state': state, 'phase': phase, 'worker_pid': os.getpid(), 'session': str(self.session),
                   'baseline_session': str(self.survey), 'remote': self.remote,
                   'updated_at': datetime.now().astimezone().isoformat(), **values}
        if self.resume:
            payload['resume_session'] = str(self.resume)
        for attempt in range(10):
            try:
                atomic_json(self.session / 'STATUS.json', payload)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(.1)

    def await_survey(self):
        self.status('running', 'waiting for the robot-only warehouse baseline survey')
        deadline = time.monotonic() + 60 * 55
        while time.monotonic() < deadline:
            source = retry_file(self.survey / 'STATUS.json')
            if source.get('state') in ('local_ready', 'passed'):
                folder = Path(read(self.survey / 'datasets.json')['survey'])
                if not read(folder / 'validation_report.json')['passed']:
                    raise RuntimeError('The baseline RGB-D survey did not pass automatic validation')
                return folder
            if source.get('state') in ('failed', 'interrupted'):
                raise RuntimeError(f"Baseline capture stopped: {source.get('detail')}")
            time.sleep(12)
        raise TimeoutError('High-resolution baseline survey did not complete within 55 minutes')

    def collect(self, source):
        phase = ('collecting missing independent robot views' if self.resume else
                 'running fixed, next-best-view and independent validation routes')
        self.status('running', phase)
        capture = self.session / 'capture'
        capture.mkdir()
        config = read(self.session / 'settings.json')
        start = config['initial_world_pose']
        request = {'coverage': config, 'survey': str(source)}
        if self.resume:
            recovery = read(self.session / 'holdout_recovery.json')
            start = recovery['initial_world_pose']
            request.update(resume_capture=str(self.resume / 'capture'), recovery_stations=recovery['stations'])
        request['trial'] = {'public': {'initial_world_pose': start}}
        atomic_json(capture / 'episode_request.json', request)
        code = run_scene(capture, fixture=ROOT / 'tools/inspection_evaluation/warehouse_fixture.py',
                         episode=HERE / 'episode.py', nav_config=configure_navigation(capture),
                         episode_timeout=7200, camera_overrides=config['camera'])
        result_path = capture / 'episode_result.json'
        if result_path.exists():
            result = read(result_path)
            if result['state'] == 'review_required':
                return None, result
        if code:
            raise RuntimeError(f'Coverage survey stopped. Inspect {capture / "episode.err.log"} and scene_job_error.txt')
        return capture, read(result_path)

    def transfer(self, archive, destination):
        with archive.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        self.server.copy(archive, f'{self.server.host}:{self.remote}/{archive.name}', timeout=5400)
        self.ssh(f"cd {self.remote} && printf '%s  %s\\n' {digest} {archive.name} | sha256sum -c -")
        self.ssh(f'cd {self.remote} && /usr/bin/python3 -m zipfile -e {archive.name} {destination}', timeout=1800)

    def prepare_remote(self):
        source = self.session / 'coverage_source.zip'
        with ZipFile(source, 'w', ZIP_DEFLATED) as archive:
            for folder in ('scene_coverage', 'twin_update', 'feature_extraction', 'task_planning'):
                for file in sorted((ROOT / 'server' / folder).glob('*.py')):
                    archive.write(file, file.relative_to(ROOT).as_posix())
            for name in ('coverage.py', 'floor_geometry.py'):
                file = HERE / name
                archive.write(file, file.relative_to(ROOT).as_posix())
            script = ROOT / 'tools/twin_update/quality_train.sh'
            archive.writestr(script.relative_to(ROOT).as_posix(), script.read_bytes().replace(b'\r\n', b'\n'))
        self.ssh(f'mkdir -p {self.server.runs} && mkdir {self.remote} && mkdir {self.remote}/source')
        self.transfer(source, 'source')

    def upload(self, capture):
        self.status('running', 'packaging validated robot images, depths and camera calibrations')
        images = self.session / 'robot_rgbd.zip'
        folder = capture / 'sensor'
        with ZipFile(images, 'w', ZIP_DEFLATED, compresslevel=1) as archive:
            archive.write(folder / 'sensor_manifest.json', 'sensor_manifest.json')
            for row in read(folder / 'sensor_manifest.json')['frames']:
                for filename in ('rgb.png', 'depth.npy'):
                    relative = Path('frames') / row['id'] / filename
                    archive.write(folder / relative, relative.as_posix())
        self.status('running', 'transferring robot-only sensor data and verifying SHA-256')
        self.prepare_remote()
        self.ssh(f'mkdir {self.remote}/input')
        self.transfer(images, 'input')
        self.transfer_settings(capture)

    def transfer_settings(self, capture):
        metadata = self.session / 'coverage_protocol.zip'
        with ZipFile(metadata, 'w', ZIP_DEFLATED) as archive:
            archive.write(capture / 'episode_result.json', 'capture_report.json')
            archive.write(self.session / 'settings.json', 'settings.json')
        self.transfer(metadata, '.')

    def start_training(self, mode, extra_args):
        arguments = ' '.join((self.remote, mode, self.server.project, *extra_args))
        launch = f'cd {self.remote}/source && bash tools/twin_update/quality_train.sh {arguments}'
        deadline = time.monotonic() + 24 * 3600
        while time.monotonic() < deadline:
            result = self.ssh(launch, check=False)
            if result.returncode == 0:
                return
            if result.returncode != 75:
                raise RuntimeError(f'GPU launch failed: {result.stderr.strip()} {result.stdout.strip()}')
            self.status('running', 'waiting for an idle project CUDA GPU')
            time.sleep(120)
        raise TimeoutError('No idle CUDA GPU became available within 24 hours')

    def fit(self, mode='scene_coverage', result_folder='result', smoke_folder='smoke', extra_args=(), *, started=False,
            report_name='report.json', comparison_name='comparisons'):
        if not started:
            self.start_training(mode, extra_args)

        poll = (f'cd {self.remote} && '
                f'if test -s {mode}.exit; then cat {mode}.exit; else echo pending; fi; '
                f'if test -s {result_folder}/STATUS.json; then cat {result_folder}/STATUS.json; '
                f'elif test -s {smoke_folder}/STATUS.json; then cat {smoke_folder}/STATUS.json; fi')
        deadline = time.monotonic() + 96 * 3600
        while time.monotonic() < deadline:
            try:
                exit_code, _, raw = self.ssh(poll).stdout.partition('\n')
            except (OSError, subprocess.SubprocessError):
                time.sleep(45)
                continue
            result = json.loads(raw) if raw.strip() else None
            if exit_code != 'pending':
                if exit_code != '0':
                    tail = self.ssh(f'tail -n 18 {self.remote}/{mode}.log').stdout
                    raise RuntimeError(f'GPU worker exit {exit_code}\n{tail}')
                if report_name:
                    self.download(f'{result_folder}/report.json', self.session / report_name)
                if comparison_name:
                    target = self.session / comparison_name
                    self.download(f'{result_folder}/comparisons', target, '-r')
                return result
            self.status('running', 'server CUDA smoke or training in progress', remote_status=result)
            time.sleep(45)
        raise TimeoutError('GPU scene-coverage worker exceeded the monitoring window')

    def run(self):
        try:
            source = self.await_survey()
            capture, report = self.collect(source)
            if capture is None:
                self.status('review_required', 'collection fell short of the paired-shot or holdout target', capture=report)
                return 2
            self.upload(capture)
            final = self.fit()
            self.status(final['state'], 'independent robot coverage and render results downloaded', trainer=final)
            return 0 if final['state'] == 'passed' else 2
        except Exception as error:
            traceback.print_exc()
            self.status('failed', 'workflow stopped', detail=str(error))
            return 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('survey', type=Path)
    parser.add_argument('--resume-from', type=Path)
    args = parser.parse_args()
    session, survey = args.session.resolve(), args.survey.resolve()
    if not RUN_NAME.fullmatch(session.name) or session.parent != ROOT / 'local_runs/scene_coverage':
        parser.error('Expected a generated local scene coverage run')
    if not RUN_NAME.fullmatch(survey.name) or survey.parent != ROOT / 'local_runs/rgbd_capture':
        parser.error('Expected a local robot RGB-D capture session')
    if (session / 'STATUS.json').exists():
        parser.error('Choose an unused run directory')
    settings = ROOT / 'configs/scene_coverage/warehouse.json'
    resume = args.resume_from.resolve() if args.resume_from else None
    if resume:
        if not RUN_NAME.fullmatch(resume.name) or resume.parent != session.parent or resume == session:
            parser.error('Expected a separate scene coverage run to resume')
        prior = read(resume / 'STATUS.json')
        if prior['state'] != 'review_required' or Path(prior['baseline_session']).resolve() != survey:
            parser.error('Resume requires a review-required run with the same baseline')
        settings = resume / 'settings.json'
        shutil.copyfile(ROOT / 'configs/scene_coverage/holdout_recovery.json', session / 'holdout_recovery.json')
    shutil.copyfile(settings, session / 'settings.json')
    sys.exit(Job(session, survey, resume).run())
