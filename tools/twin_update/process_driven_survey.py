"""Wait for a verified driving survey and evaluate the actual robot RGB-D on the server."""

import argparse
from pathlib import Path
import re
import shutil
import time
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

from complete_driven_survey import audit_primary_contacts, complete
from multi_scene_updates import archive_partitions
from process_job import ROOT, Job as ProcessState, read
from quality_transfer import SurveyJob
from remote import server_path


class DrivenUpdate(SurveyJob):
    def __init__(self, session):
        super().__init__(session)
        self.state = ProcessState(session)
        self.state.remote = self.remote
        self.quality = read(session / "LAUNCH.json")["action"] == "DriveQualitySurvey"

    def report(self, state, phase, detail=None):
        for attempt in range(12):
            try:
                self.state.status(state, phase, detail)
                return
            except PermissionError:
                if attempt == 11:
                    raise
                time.sleep(.05 * (attempt + 1))

    def wait_capture(self):
        self.report("running", "waiting for successful Nav2 collection and synchronized RGB-D")
        for _ in range(600 if self.quality else 420):
            path = self.session / "STATUS.json"
            state = read(path)["state"] if path.is_file() else None
            if state == "failed":
                if not self.quality:
                    raise RuntimeError("The driving survey failed; see episode_error.txt")
                complete(self.session, self.report)
                break
            if state == "passed":
                break
            if self.quality and state == "running":
                audit_primary_contacts(self.session)
            time.sleep(4)
        else:
            raise TimeoutError("The drive did not finish within the capture window")
        result = read(self.session / "episode_result.json")
        driven = [row for row in read(self.session / "navigation.json") if row.get("accepted_for_survey")]
        if (result["state"] != "passed" or result["contact_by_object"] or len(driven) != result["views"]
                or any(row["status"] != "succeeded" or row["feedback_path_length_m"] < .10 for row in driven)
                or min(result["training_views"], result["evaluation_views"]) < 3
                or (self.quality and result["validation_views"] < 2)):
            raise ValueError("Capture lacks sufficient verified Nav2 visits or recorded non-floor contacts")

    def stage_new_run(self):
        self.report("running", "packing live camera views and evaluation annotations")
        observations = self.session / "driven_observations.zip"
        partitions = ("train", "validation", "test") if self.quality else ("train", "test")
        archive_partitions(self.session / "sensor", observations, partitions)
        oracle = self.session / "evaluation_truth.zip"
        with ZipFile(oracle, "w", ZIP_DEFLATED) as bundle:
            bundle.write(self.session / "oracle/warehouse_navigation.json", "oracle.json")
        self.output(f"mkdir {self.remote} && mkdir {self.remote}/source {self.remote}/input {self.remote}/truth")
        self.report("running", "transferring verified Nav2 survey to the server")
        for archive, side in ((self.archive_source(), "source"), (observations, "input"), (oracle, "truth")):
            self.transfer(archive, side)

    def stage_reference_resume(self):
        self.report("running", "staging the update with the saved reference checkpoint")
        self.output(f"cd {self.remote} && test -s reference_quality/report.json && test -s reference_quality/scene.pt "
            "&& test -s truth/oracle.json && test -s input/train/sensor_manifest.json "
            "&& test -s input/validation/sensor_manifest.json && test -s input/test/sensor_manifest.json "
            "&& test ! -e result && test ! -e driven_quality_resume.exit && mkdir -p source_resume")
        self.transfer(self.archive_source("quality_resume_source.zip"), "source_resume")
        self.download(f"{self.remote}/reference_quality/report.json", self.session / "reference_quality.json")

    def run(self, resume_reference=False):
        try:
            if resume_reference:
                log = self.session / "processing_error.txt"
                if log.is_file() and not (self.session / "processing_before_resume.txt").exists():
                    shutil.copy2(log, self.session / "processing_before_resume.txt")
            self.wait_capture()
            if resume_reference:
                self.stage_reference_resume()
                mode, source, smoke_dir = "driven_quality_resume", "source_resume", "smoke_resume"
            else:
                self.stage_new_run()
                mode = "driven_quality" if self.quality else "driven_update"
                source, smoke_dir = "source", "smoke"
            paths = [server_path("REFERENCE_SNAPSHOT")]
            if mode == "driven_quality":
                paths.append(server_path("QUALITY_REPLAY"))
            self.launch_survey(f"{self.remote}/{source}", self.remote, mode, *paths)
            self.report("running", "starting server RGB-D update smoke test")
            for _ in range(7200):
                trainer = self.remote_state("result/STATUS.json", mode)
                if trainer.get("state") in ("passed", "review_required"):
                    code = self.output(f"if test -s {self.remote}/{mode}.exit; then cat {self.remote}/{mode}.exit; fi")
                    if code == "0":
                        self.download(f"{self.remote}/result/report.json", self.session / "report.json")
                        self.download(f"{self.remote}/result/comparisons", self.session, "-r")
                        if self.quality:
                            self.download(f"{self.remote}/reference_quality/report.json", self.session / "reference_quality.json")
                        self.report(trainer["state"], "Nav2-driven update evaluated and report downloaded", trainer)
                        return 0
                elif trainer:
                    self.report("running", trainer["phase"], trainer)
                else:
                    smoke = self.remote_state(f"{smoke_dir}/STATUS.json", mode)
                    if smoke:
                        self.report("running", "checking actual robot RGB-D and the update optimizer", smoke)
                    elif self.quality and not resume_reference:
                        reference = self.remote_state("reference_quality/STATUS.json", mode)
                        if reference:
                            self.report("running", "refining the warehouse background on robot viewpoints", reference)
                time.sleep(12)
            raise TimeoutError("Server did not publish a finished robot-driven update evaluation")
        except Exception as error:
            (self.session / "processing_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            self.report("failed", "driven survey pipeline stopped", str(error))
            return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--resume-reference", action="store_true")
    args = parser.parse_args()
    session = args.session.resolve()
    if (session.parent != (ROOT / "local_runs/twin_update").resolve()
            or not re.fullmatch(r"run_\d{8}_\d{6}_\d{3}", session.name)
            or read(session / "LAUNCH.json").get("action") not in {"DriveSurvey", "DriveQualitySurvey"}):
        parser.error("Expected a robot-driven survey run")
    job = DrivenUpdate(session)
    if args.resume_reference and (not job.quality or read(session / "STATUS.json")["state"] != "passed"):
        parser.error("Reference resume requires a completed robot-driven quality survey")
    raise SystemExit(job.run(args.resume_reference))
