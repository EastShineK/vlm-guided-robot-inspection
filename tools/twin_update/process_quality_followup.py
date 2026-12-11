"""Stage new observations and monitor the detached warehouse quality experiments."""

import argparse
from pathlib import Path
import re
import subprocess
import time
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

from collect_quality_followup import ORACLE
from multi_scene_updates import archive_partitions
from process_job import ROOT, Job as ProcessState, read
from quality_transfer import SurveyJob
from remote import server_path
from server.target_verification.protocol import write_json


class Followup(SurveyJob):
    def __init__(self, session):
        super().__init__(session)
        settings = read(session / "LAUNCH.json")
        source = settings["source_run"]
        if settings["action"] != "QualityFollowup" or not re.fullmatch(r"run_\d{8}_\d{6}_\d{3}", source):
            raise ValueError("Expected an existing warehouse quality follow-up")
        self.source = f"{self.server.runs}/{source}"
        self.state = ProcessState(session)
        self.state.remote = self.remote

    def report(self, state, phase, detail=None):
        for attempt in range(12):
            try:
                self.state.status(state, phase, detail)
                return
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(.05 * (attempt + 1))

    def wait_inputs(self):
        mode = "object_quality_study"
        manifest = self.session / "STATUS.json"
        object_ready = False
        for _ in range(360):
            capture = read(manifest) if manifest.is_file() else {}
            if not object_ready:
                study = self.remote_state("object_study/STATUS.json", mode)
                if study:
                    write_json(self.session / "OBJECT_STATUS.json", study)
                if study.get("state") == "passed":
                    exit_code = self.output(f"cd {self.remote} && if test -s {mode}.exit; then cat {mode}.exit; fi")
                    if exit_code == "0":
                        self.download(f"{self.remote}/object_study/report.json", self.session / "object_study.json")
                        object_ready = True
            if capture.get("state") == "failed":
                raise RuntimeError(f"New Nav2 viewpoints remain incomplete: {capture.get('missing_views', capture.get('detail'))}")
            if capture.get("state") == "passed" and object_ready:
                return
            self.report("running", "waiting for new Nav2 views and the object quality study",
                        {"capture": capture.get("state"), "object_study_complete": object_ready})
            time.sleep(10)
        raise TimeoutError("Background survey or object study did not finish before the input deadline")

    def stage(self):
        self.report("running", "packing and verifying new RGB-D partitions")
        observations = self.session / "followup_observations.zip"
        archive_partitions(self.session / "sensor", observations, ("train", "validation", "test"))
        metadata = self.session / "followup_metadata.zip"
        with ZipFile(metadata, "w", ZIP_DEFLATED) as bundle:
            bundle.write(self.session / ORACLE, ORACLE.as_posix())
            bundle.write(self.session / "followup_settings.json", "followup_settings.json")
        self.output(f"cd {self.remote} && test ! -e result && mkdir -p input followup_source")
        for archive, side in ((self.archive_source("followup_source.zip"), "followup_source"),
                              (observations, "input"), (metadata, ".")):
            self.transfer(archive, side)

    def run(self):
        mode = "warehouse_quality_followup"
        self.wait_inputs()
        self.stage()
        self.report("running", "starting localized background training on the server")
        for _ in range(120):
            try:
                self.launch_survey(f"{self.remote}/followup_source", self.remote, mode, self.source,
                                   server_path("REFERENCE_SNAPSHOT"))
                break
            except subprocess.CalledProcessError as error:
                if error.returncode != 75:
                    raise
                self.report("running", "waiting for a free server GPU")
                time.sleep(20)
        else:
            raise TimeoutError("No server GPU became available for the warehouse background patch")
        for _ in range(3600):
            result = self.remote_state("result/STATUS.json", mode)
            if result.get("state") in ("passed", "review_required"):
                exit_code = self.output(f"cd {self.remote} && if test -s {mode}.exit; then cat {mode}.exit; fi")
                if exit_code == "0":
                    self.download(f"{self.remote}/result/report.json", self.session / "report.json")
                    self.download(f"{self.remote}/result/comparisons", self.session, "-r")
                    self.report(result["state"], "fresh-view evaluation and comparison renders downloaded", result)
                    return
            elif result:
                self.report("running", result["phase"], result)
            time.sleep(10)
        raise TimeoutError("The server did not publish the final quality evaluation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path)
    session = parser.parse_args().session.resolve()
    if session.parent != ROOT / "local_runs/twin_update" or not re.fullmatch(r"run_\d{8}_\d{6}_\d{3}", session.name):
        parser.error("Expected a project quality follow-up run")
    worker = Followup(session)
    try:
        worker.run()
    except Exception as error:
        (session / "processing_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        worker.report("failed", "warehouse quality follow-up stopped", str(error))
        raise
