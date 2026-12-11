"""Continue a detached silhouette experiment through conditional capture and fresh evaluation."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import time
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

from collect_quality_followup import ORACLE, run as collect
from multi_scene_updates import archive_partitions
from process_job import ROOT, Job as ProcessState, read
from quality_transfer import SurveyJob
from remote import server_path


RUN_ID = r"run_\d{8}_\d{6}_\d{3}"


class BoundaryJob(SurveyJob):
    def __init__(self, session):
        super().__init__(session)
        launch = read(session / "LAUNCH.json")
        if launch["action"] != "BoundaryQuality" or not all(re.fullmatch(RUN_ID, launch[name])
                                                            for name in ("history", "recent")):
            raise ValueError("Expected an existing silhouette experiment")
        self.history, self.recent = (session.parent / launch[name] for name in ("history", "recent"))
        self.state = ProcessState(session)
        self.state.remote = self.remote

    def report(self, state, phase, details=None):
        for attempt in range(12):
            try:
                self.state.status(state, phase, details)
                return
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(.06 * (attempt + 1))

    def wait_repair(self, *, boundary_only):
        for _ in range(360):
            result = self.remote_state("repair/STATUS.json", "boundary_repair")
            if boundary_only:
                raw = self.output(f"cd {self.remote} && if test -s repair/boundary_report.json; then cat repair/boundary_report.json; fi")
                if raw:
                    self.download(f"{self.remote}/repair/boundary_report.json", self.session / "boundary_report.json")
                    return json.loads(raw)["south_reobservation_required"]
            elif result.get("state") == "review_required":
                code = self.output(f"cd {self.remote} && if test -s boundary_repair.exit; then cat boundary_repair.exit; fi")
                if code == "0":
                    self.download(f"{self.remote}/repair/report.json", self.session / "repair_report.json")
                    self.download(f"{self.remote}/repair/comparisons", self.session / "repair_comparisons", "-r")
                    return
            smoke = self.remote_state("smoke/STATUS.json", "boundary_repair") if not result else {}
            progress = result or smoke
            self.report("running", progress.get("phase", "waiting for server silhouette training"), progress)
            time.sleep(10)
        raise TimeoutError("The server did not finish the silhouette and floor study")

    def gather(self, targeted):
        confirmation = self.session / "confirmation"
        confirmation.mkdir(exist_ok=True)
        self.report("running", "collecting new confirmation viewpoints",
                    {"south_reobservation_required": targeted})
        previous = confirmation / "episode_result.json"
        if previous.is_file():
            if read(previous)["state"] == "passed":
                return confirmation
            raise RuntimeError(f"The confirmation survey is incomplete: {read(previous)['missing_views']}")
        settings = read(ROOT / "configs/twin_update/warehouse_silhouette_confirmation.json")
        if not targeted:
            settings["minimum_views"].update(train=0, validation=0)
            for route in settings["routes"]:
                route["minimum_views"].update(train=0, validation=0)
        if collect(confirmation, self.history, settings=settings, excluded_sources=(self.recent,)):
            raise RuntimeError(f"The confirmation survey is incomplete: {read(previous)['missing_views']}")
        return confirmation

    def stage_confirmation(self, local, targeted):
        self.report("running", "packing verified RGB-D from new viewpoints")
        data = self.session / "confirmation_observations.zip"
        splits = ("train", "validation", "test") if targeted else ("test",)
        archive_partitions(local / "sensor", data, splits)
        truth = self.session / "confirmation_oracle.zip"
        with ZipFile(truth, "w", ZIP_DEFLATED) as bundle:
            bundle.write(local / ORACLE, ORACLE.as_posix())
        self.output(f"cd {self.remote} && test ! -e result && mkdir -p confirmation_source confirmation/input")
        source = self.archive_source("confirmation_source.zip")
        for archive, target in ((source, "confirmation_source"), (data, "confirmation/input"), (truth, "confirmation")):
            self.transfer(archive, target)

    def evaluate(self):
        mode = "boundary_confirmation"
        for attempt in range(120):
            try:
                self.launch_survey(f"{self.remote}/confirmation_source", self.remote, mode,
                                   f"{self.server.runs}/{self.recent.name}", f"{self.server.runs}/{self.history.name}",
                                   server_path("REFERENCE_SNAPSHOT"))
                break
            except subprocess.CalledProcessError as error:
                if error.returncode != 75 or attempt == 119:
                    raise
                self.report("running", "waiting for an available server GPU")
                time.sleep(20)
        for _ in range(3600):
            result = self.remote_state("result/STATUS.json", mode)
            if result.get("state") in ("passed", "review_required"):
                code = self.output(f"cd {self.remote} && if test -s {mode}.exit; then cat {mode}.exit; fi")
                if code == "0":
                    self.download(f"{self.remote}/result/report.json", self.session / "report.json")
                    self.download(f"{self.remote}/result/comparisons", self.session, "-r")
                    self.report(result["state"], "new-view silhouette evaluation downloaded", result)
                    return
            elif result:
                self.report("running", result["phase"], result)
            time.sleep(10)
        raise TimeoutError("The server did not publish the fresh-view evaluation")

    def run(self):
        self.report("running", "monitoring the silhouette fit and floor color comparison")
        targeted = self.wait_repair(boundary_only=True)
        confirmation = self.gather(targeted)
        self.wait_repair(boundary_only=False)
        self.stage_confirmation(confirmation, targeted)
        self.evaluate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path)
    session = parser.parse_args().session.resolve()
    if session.parent != ROOT / "local_runs/twin_update" or not re.fullmatch(RUN_ID, session.name):
        parser.error("Expected an existing project silhouette experiment")
    worker = BoundaryJob(session)
    try:
        worker.run()
    except Exception as error:
        (session / "processing_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        worker.report("failed", "silhouette follow-up stopped", str(error))
        raise
