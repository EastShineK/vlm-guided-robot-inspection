"""Transfer a verified warehouse capture and monitor the detached view-count study."""

import argparse
from pathlib import Path
import re
import subprocess
import time
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

from capture_multiview_survey import SPLITS
from complete_driven_survey import ORACLE
from multi_scene_updates import archive_partitions
from process_job import ROOT, Job as ProcessState, read
from quality_transfer import SurveyJob
from remote import server_path


RUN_ID = r"run_\d{8}_\d{6}_\d{3}"
SETTINGS = ROOT / "configs/twin_update/warehouse_multiview_study.json"
MODE = "multiview_quality_study"


class ViewStudy(SurveyJob):
    def __init__(self, session):
        super().__init__(session)
        source = read(session / "LAUNCH.json")
        if source["action"] != "ProcessMultiviewStudy" or not re.fullmatch(RUN_ID, source["capture_run"]):
            raise ValueError("Expected a warehouse view-count study")
        self.capture = session.parent / source["capture_run"]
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
                time.sleep(.06 * (attempt + 1))

    def stage(self):
        capture = read(self.capture / "episode_result.json")
        planned = read(SETTINGS)["minimum_views"]
        if capture["state"] != "passed" or not capture["coverage"]["meets_diversity_target"] or capture["views"] != planned:
            raise ValueError("The survey does not match the verified training, validation, and test counts")
        self.report("running", "packing the 270 verified RGB-D pairs", {"capture": self.capture.name})
        observations = self.session / "multiview_observations.zip"
        archive_partitions(self.capture / "sensor", observations, SPLITS)
        metadata = self.session / "multiview_metadata.zip"
        with ZipFile(metadata, "w", ZIP_DEFLATED) as bundle:
            bundle.write(self.capture / ORACLE, ORACLE.as_posix())
            bundle.write(SETTINGS, "multiview_settings.json")
        self.output(f"mkdir {self.remote} && mkdir {self.remote}/source {self.remote}/input")
        self.report("running", "transferring and verifying the three RGB-D partitions on the server")
        files = ((self.archive_source("multiview_source.zip"), "source"), (observations, "input"), (metadata, "."))
        for archive, directory in files:
            self.transfer(archive, directory)

    def run(self):
        self.stage()
        for attempt in range(120):
            try:
                self.launch_survey(f"{self.remote}/source", self.remote, MODE,
                                   server_path("MULTIVIEW_INITIAL"), server_path("REFERENCE_SNAPSHOT"))
                break
            except subprocess.CalledProcessError as error:
                if error.returncode != 75 or attempt == 119:
                    raise
                self.report("running", "waiting for an available server GPU")
                time.sleep(20)
        self.report("running", "running the CUDA preflight on the registered RGB-D")
        for _ in range(3600):
            result = self.remote_state("result/STATUS.json", MODE)
            if result.get("state") in ("passed", "review_required"):
                exit_code = self.output(f"cd {self.remote} && if test -s {MODE}.exit; then cat {MODE}.exit; fi")
                if exit_code == "0":
                    for filename in ("report.json", "view_subsets.json"):
                        self.download(f"{self.remote}/result/{filename}", self.session / filename)
                    self.download(f"{self.remote}/result/comparisons", self.session, "-r")
                    self.report(result["state"], "view-count and floor comparison reports downloaded", result)
                    return
            else:
                progress = result or self.remote_state("smoke/STATUS.json", MODE)
                if progress:
                    self.report("running", progress["phase"], {**progress, "stage": "study" if result else "smoke"})
            time.sleep(10)
        raise TimeoutError("The server did not finish the multiview study")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path)
    session = parser.parse_args().session.resolve()
    if session.parent != ROOT / "local_runs/twin_update" or not re.fullmatch(RUN_ID, session.name):
        parser.error("Expected a new warehouse view-count study")
    worker = ViewStudy(session)
    try:
        worker.run()
    except Exception as error:
        (session / "processing_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        worker.report("failed", "multiview comparison stopped", str(error))
        raise
