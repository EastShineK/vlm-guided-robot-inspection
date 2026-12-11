"""Stage real CUDA checks, transfer the sensor survey and monitor the detached trainer."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import time
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

from remote import ROOT, Server, server_path


class Job:
    def __init__(self, session):
        self.session = session
        self.remote = None

    def output(self, command):
        return self.server.ssh(command, capture_output=True, encoding="utf-8").stdout.strip()

    def update(self, state, phase, extra=None):
        path = self.session / "TRAIN_STATUS.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({"state": state, "phase": phase, "worker_pid": os.getpid(), "remote": self.remote,
                        "updated_at": datetime.now().astimezone().isoformat(), **(extra or {})}, indent=2), encoding="utf-8")
        temp.replace(path)

    def archive_source(self, filename="quality_source.zip"):
        path = self.session / filename
        with ZipFile(path, "w", ZIP_DEFLATED) as bundle:
            for entry in ("server/twin_update", "server/feature_extraction", "server/task_planning"):
                for file in (ROOT / entry).glob("*.py"):
                    bundle.write(file, file.relative_to(ROOT))
            script = ROOT / "tools/twin_update/quality_train.sh"
            bundle.writestr(script.relative_to(ROOT).as_posix(), script.read_bytes().replace(b"\r\n", b"\n"))
            settings = ROOT / "configs/twin_update/high_detail.json"
            bundle.write(settings, settings.relative_to(ROOT))
        return path

    def archive_sensor(self):
        path = self.session / "sensor_survey.zip"
        manifest = self.session / "sensor_manifest.json"
        with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
            archive.write(manifest, "sensor_manifest.json")
            for row in json.loads(manifest.read_text(encoding="utf-8"))["frames"]:
                name = row["id"]
                if not re.fullmatch(r"\d{4}_(reference|a|b)", name):
                    raise ValueError(f"Invalid sensor frame name {name}")
                for image in ("rgb.png", "depth.npy"):
                    relative = Path("frames") / name / image
                    archive.write(self.session / relative, relative.as_posix())
        return path

    def transfer(self, archive, subfolder):
        with archive.open("rb") as content:
            digest = hashlib.file_digest(content, "sha256").hexdigest()
        self.server.copy(archive, f"{self.server.host}:{self.remote}/{archive.name}", timeout=3600)
        self.server.ssh(f"cd {self.remote} && printf '%s  %s\\n' {digest} {archive.name} | sha256sum -c -")
        # Expansion is disk work of the remote worker; process creation only happens after expansion succeeds.
        self.server.ssh(f"cd {self.remote} && /usr/bin/python3 -m zipfile -e {archive.name} {subfolder}",
                        timeout=1800)

    def remote_state(self, filename, mode):
        raw = self.output(f"cd {self.remote} && if test -s {filename}; then cat {filename}; fi")
        info = json.loads(raw) if raw else {}
        exit_code = self.output(f"cd {self.remote} && if test -s {mode}.exit; then cat {mode}.exit; fi")
        if exit_code and exit_code != "0":
            tail = self.output(f"tail -n 18 {self.remote}/{mode}.log")
            raise RuntimeError(f"{mode} stopped with code {exit_code}\n{tail}")
        return info

    def launch(self, mode):
        server = self.server
        server.ssh(f"cd {self.remote}/source && bash tools/twin_update/quality_train.sh {self.remote} {mode} "
                   f"{server.project} {server.base} {server.memory} {self.legacy_capture} {self.legacy_split} {self.previous}")

    def run(self):
        try:
            self.server = Server(self.session.name, "twin_quality")
            self.remote = self.server.run
            self.legacy_capture = server_path("LEGACY_CAPTURE")
            self.legacy_split = server_path("LEGACY_SPLIT")
            self.previous = server_path("FEATURE_RUN")
            self.update("running", "staging the CUDA optimizer precheck")
            source = self.archive_source()
            self.server.ssh(f"mkdir -p {self.server.runs} && mkdir {self.remote} && "
                            f"mkdir {self.remote}/source {self.remote}/input")
            self.transfer(source, "source")
            self.launch("precheck")
            for _ in range(120):
                status = self.remote_state("PRECHECK.json", "precheck")
                self.update("running", "validating CUDA RGB-D optimization", {"precheck": status})
                if status.get("state") == "passed":
                    break
                time.sleep(4)
            else:
                raise TimeoutError("The CUDA precheck did not finish")
            for _ in range(900):
                path = self.session / "STATUS.json"
                source = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
                if source.get("state") == "failed":
                    raise RuntimeError("The high-resolution sensor survey stopped")
                if source.get("state") == "passed":
                    break
                self.update("running", "waiting for the dense sensor survey", {"precheck": status})
                time.sleep(8)
            else:
                raise TimeoutError("The dense sensor survey did not finish")
            self.update("running", "packing and transferring high-resolution RGB-D", {"precheck": status})
            self.transfer(self.archive_sensor(), "input")
            self.launch("full")
            self.update("running", "starting full quality refinement", {"precheck": status})
            for _ in range(9000):
                remote = self.remote_state("STATUS.json", "full")
                if remote.get("state") in ("passed", "review_required"):
                    self.server.copy(f"{self.server.host}:{self.remote}/result/report.json", self.session / "report.json")
                    self.server.copy(f"{self.server.host}:{self.remote}/result/comparisons", self.session, "-r")
                    self.update(remote["state"], "held-out report and previews downloaded", {"trainer": remote})
                    return 0 if remote["state"] == "passed" else 2
                if remote:
                    self.update("running", remote["phase"], {"trainer": remote})
                time.sleep(15)
            raise TimeoutError("The trainer did not publish a final state")
        except Exception as error:
            (self.session / "training_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            self.update("failed", "quality refinement stopped", {"detail": str(error)})
            return 1


class SurveyJob(Job):
    def __init__(self, session, experiment="twin_update", *, run_id=None):
        super().__init__(session)
        self.server = Server(run_id or session.name, experiment, require_base=False)
        self.remote = self.server.run

    def download(self, source, destination, *options):
        self.server.copy(f"{self.server.host}:{source}", destination, *options, timeout=3600)

    def launch_survey(self, source, run, mode, *paths):
        arguments = " ".join((run, mode, self.server.project, *paths))
        self.server.ssh(f"cd {source} && bash tools/twin_update/quality_train.sh {arguments}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--session", type=Path, required=True)
    args = cli.parse_args()
    session = args.session.resolve()
    if session.parent != (ROOT / "local_runs/twin_quality").resolve() or not session.is_dir():
        cli.error("Expected a high-detail survey run")
    raise SystemExit(Job(session).run())
