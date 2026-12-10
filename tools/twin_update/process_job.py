"""Wait for the robot survey, run blind server editing, and collect the score."""

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
import traceback
from zipfile import ZipFile, ZIP_DEFLATED


from remote import ROOT, Server


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def zip_source(target):
    with ZipFile(target, "w", ZIP_DEFLATED) as bundle:
        for relative in ("server/twin_update", "server/feature_extraction", "server/task_planning", "tools/twin_update"):
            for path in (ROOT / relative).glob("*"):
                if path.suffix == ".py":
                    bundle.write(path, path.relative_to(ROOT))
                elif path.suffix == ".sh":
                    bundle.writestr(path.relative_to(ROOT).as_posix(), path.read_bytes().replace(b"\r\n", b"\n"))
        for config in ("configs/semantic_memory/open_vocab_small_v1.json", "configs/object_query/qwen_parser.json"):
            bundle.write(ROOT / config, config)


def zip_observations(session, target):
    with ZipFile(target, "w", ZIP_DEFLATED) as bundle:
        for name in ("survey_index.json", "episode_result.json", "navigation.json"):
            bundle.write(session / name, name)
        for row in read(session / "survey_index.json")["frames"]:
            folder = Path(row["path"])
            if folder.parts[0] != "captures" or ".." in folder.parts or folder.is_absolute():
                raise ValueError("Unexpected survey path")
            for name in ("capture.json", "depth.npy", "live_rgb.png"):
                path = folder / name
                bundle.write(session / path, path)


def reuse_survey(source, session):
    if read(source / "STATUS.json")["state"] != "passed":
        raise ValueError("Reprocessing requires a validated survey")
    for name in ("survey_index.json", "episode_result.json", "navigation.json", "STATUS.json"):
        shutil.copyfile(source / name, session / name)
    shutil.copytree(source / "oracle", session / "oracle")
    for row in read(source / "survey_index.json")["frames"]:
        relative = Path(row["path"])
        if relative.parts[0] != "captures" or ".." in relative.parts or relative.is_absolute():
            raise ValueError("Unexpected reused capture path")
        dest = session / relative
        dest.mkdir(parents=True)
        for name in ("capture.json", "depth.npy", "live_rgb.png"):
            os.link(source / relative / name, dest / name)
    (session / "capture_source.txt").write_text(source.name + "\n", encoding="utf-8")


class Job:
    def __init__(self, session):
        self.session = session
        self.remote = None

    def status(self, state, phase, detail=None):
        path = self.session / "PROCESS_STATUS.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps({"state": state, "phase": phase, "detail": detail,
                   "worker_pid": os.getpid(), "remote": self.remote,
                   "updated_at": datetime.now().astimezone().isoformat()}, indent=2), encoding="utf-8")
        temporary.replace(path)

    def wait_capture(self):
        self.status("running", "waiting for robot survey")
        for _ in range(540):
            status = self.session / "STATUS.json"
            if status.is_file():
                state = read(status)["state"]
                if state == "failed":
                    raise RuntimeError("Robot capture failed; see episode_error.txt and scene_job_error.txt")
                if state == "passed":
                    return
            time.sleep(5)
        raise TimeoutError("The robot survey did not complete")

    def prepare(self):
        server = self.server
        obs = self.session / "observations.zip"
        code = self.session / "server_source.zip"
        zip_observations(self.session, obs)
        zip_source(code)
        server.ssh(f"mkdir -p {server.runs} && mkdir {self.remote} && "
                   f"mkdir {self.remote}/source {self.remote}/observations {self.remote}/oracle")
        for archive, folder in ((obs, "observations"), (code, "source")):
            with archive.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            server.copy(archive, f"{server.host}:{self.remote}/{archive.name}")
            server.ssh(f"cd {self.remote} && printf '%s  %s\\n' {digest} {archive.name} | sha256sum -c - && "
                       f"/usr/bin/python3 -m zipfile -e {archive.name} {folder}")
        server.ssh(f"cd {self.remote}/source && bash tools/twin_update/server_pipeline.sh "
                   f"{self.remote} {server.project} {server.base} {server.memory}")

    def collect(self):
        server = self.server
        oracle_uploaded = False
        for _ in range(1200):
            command = (f"if test -s {self.remote}/STATUS.json; then cat {self.remote}/STATUS.json; "
                       f"elif ! tmux has-session -t =vri-twin-{self.session.name} 2>/dev/null; then exit 1; fi")
            text = server.ssh(command, capture_output=True, text=True).stdout.strip()
            if not text:
                time.sleep(3)
                continue
            remote_status = json.loads(text)
            state, phase = remote_status["state"], remote_status["phase"]
            self.status("running", phase, remote_status.get("detail"))
            if state == "awaiting_oracle" and not oracle_uploaded:
                server.copy(self.session / "oracle/cases.json", f"{server.host}:{self.remote}/oracle/cases.pending")
                server.ssh(f"mv {self.remote}/oracle/cases.pending {self.remote}/oracle/cases.json")
                oracle_uploaded = True
            if state in ("passed", "review_required"):
                for name in ("report.json", "comparison.png"):
                    server.copy(f"{server.host}:{self.remote}/result/{name}", self.session / name)
                server.copy(f"{server.host}:{self.remote}/process.log", self.session / "server.log")
                self.status(state, phase, "report.json")
                return 0 if state == "passed" else 2
            if state == "failed":
                server.copy(f"{server.host}:{self.remote}/process.log", self.session / "server.log")
                raise RuntimeError(f"The server failed while {phase}")
            time.sleep(3)
        raise TimeoutError("No final digital twin score was received")

    def run(self):
        try:
            self.server = Server(self.session.name, "twin_update")
            self.remote = self.server.run
            self.wait_capture()
            self.status("running", "transferring verified sensor observations and starting the server")
            self.prepare()
            return self.collect()
        except Exception as error:
            (self.session / "processing_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            self.status("failed", "pipeline stopped", str(error))
            return 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--session", type=Path, required=True)
    cli.add_argument("--reuse", type=Path)
    args = cli.parse_args()
    session = args.session.resolve()
    if session.parent != (ROOT / "local_runs/twin_update").resolve() or not session.is_dir():
        cli.error("Expected a digital twin survey run")
    job = Job(session)
    if args.reuse:
        source = args.reuse.resolve()
        if source.parent != session.parent or source == session:
            cli.error("Expected another survey in the digital twin runs directory")
        try:
            reuse_survey(source, session)
        except Exception as error:
            job.status("failed", "reusing captured observations", str(error))
            raise
    raise SystemExit(job.run())
