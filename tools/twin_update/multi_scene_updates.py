"""Run sensor-based fits and held-out scoring for a completed asset survey."""

import argparse
import json
from pathlib import Path
import re
import time
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

from process_job import ROOT, read
from quality_transfer import SurveyJob


def archive_partitions(scene, target, splits=("train", "test")):
    manifest = read(scene / "sensor_manifest.json")
    partitions = {split: [row for row in manifest["frames"] if row["split"] == split] for split in splits}
    poses = {split: {tuple(map(tuple, row["T_world_camera"])) for row in rows}
             for split, rows in partitions.items()}
    if (not all(partitions.values()) or len(set().union(*poses.values())) != sum(map(len, poses.values()))
            or sum(map(len, partitions.values())) != len(manifest["frames"])):
        raise ValueError(f"The {scene.name} survey has overlapping or incomplete camera partitions")
    names = set()
    with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=1) as bundle:
        for split, rows in partitions.items():
            bundle.writestr(f"{split}/sensor_manifest.json", json.dumps({**manifest, "frames": rows}))
            for row in rows:
                name = row["id"]
                if not re.fullmatch(r"trial\d{2}_\d{3}_capture[0-4]", name) or name in names:
                    raise ValueError(f"Invalid or duplicate capture identifier in {scene.name}")
                names.add(name)
                for file in ("rgb.png", "depth.npy"):
                    relative = Path("frames") / name / file
                    bundle.write(scene / relative, f"{split}/{relative.as_posix()}")


class SurveyUpdates(SurveyJob):
    def __init__(self, session):
        super().__init__(session / "updates", "twin_multi_scene", run_id=session.name)
        self.capture = session
        self.remote += "/updates"
        self.scenes = sorted((scene["id"] for scene in read(session / "survey_config.json")["scenes"]),
                             key=lambda scene: (scene != "warehouse_digital_twin", scene))
        if not self.scenes or any(not re.fullmatch(r"[a-z_]+", scene) for scene in self.scenes):
            raise ValueError("Unexpected asset survey scene name")
        self.reports = {}

    def report(self, state, phase, extra=None):
        fields = {"completed_scenes": list(self.reports), "planned_scenes": len(self.scenes), **(extra or {})}
        for attempt in range(15):
            try:
                self.update(state, phase, fields)
                return
            except PermissionError:
                if attempt == 14:
                    raise
                time.sleep(.04 * (attempt + 1))

    def execute(self, scene):
        worker = SurveyJob(self.session, "twin_multi_scene", run_id=self.capture.name)
        worker.remote = remote = f"{self.remote}/{scene}"
        local = self.session / scene
        local.mkdir()
        self.report("running", "packing disjoint RGB-D partitions", {"scene": scene})
        sensor = local / "observations.zip"
        archive_partitions(self.capture / "sensor" / scene, sensor)
        oracle = local / "evaluation_truth.zip"
        with ZipFile(oracle, "w", ZIP_DEFLATED) as bundle:
            bundle.write(self.capture / "oracle" / f"{scene}.json", "oracle.json")
        self.output(f"mkdir {remote} && mkdir {remote}/input {remote}/truth")
        self.report("running", "transferring and verifying sensor and evaluation packets", {"scene": scene})
        worker.transfer(sensor, "input")
        worker.transfer(oracle, "truth")
        self.report("running", "starting CUDA and paired update smoke test", {"scene": scene})
        self.launch_survey(f"{self.remote}/source", remote, "survey_update")
        for _ in range(18000):
            final = worker.remote_state("result/STATUS.json", "survey_update")
            if final.get("state") in ("passed", "review_required"):
                code = self.output(f"if test -s {remote}/survey_update.exit; then cat {remote}/survey_update.exit; fi")
                if code == "0":
                    self.report("running", "downloading held-out evaluation and comparison images", {"scene": scene})
                    temporary = local / "report.download.json"
                    self.download(f"{remote}/result/report.json", temporary)
                    self.download(f"{remote}/result/comparisons", local, "-r")
                    temporary.replace(local / "report.json")
                    self.reports[scene] = read(local / "report.json")
                    return
            elif final:
                self.report("running", final["phase"], {"scene": scene, "trainer": final})
            else:
                smoke = worker.remote_state("smoke/STATUS.json", "survey_update")
                if smoke:
                    self.report("running", "validating the update workflow on one object", {"scene": scene, "smoke": smoke})
            time.sleep(12)
        raise TimeoutError(f"The update campaign did not finish for {scene}")

    def run(self):
        try:
            self.report("running", "staging source snapshot for survey updates")
            self.output(f"mkdir {self.remote} && mkdir {self.remote}/source")
            self.transfer(self.archive_source(), "source")
            for scene in self.scenes:
                self.execute(scene)
            total = sum(result["evaluated_cases"] for result in self.reports.values())
            passed = sum(result["passed_cases"] for result in self.reports.values())
            state = "passed" if passed == total else "review_required"
            report = {"state": state, "passed_cases": passed, "evaluated_cases": total,
                      "scenes": {scene: {key: result[key] for key in ("state", "passed_cases", "evaluated_cases")}
                                 for scene, result in self.reports.items()}}
            (self.session / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            self.report(state, "all scene update reports and comparisons downloaded", report)
            return 0
        except Exception as error:
            (self.session / "update_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            self.report("failed", "survey update experiment stopped", {"detail": str(error)})
            return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    session = parser.parse_args().session.resolve()
    if (session.parent != (ROOT / "local_runs/twin_multi_scene").resolve()
            or not re.fullmatch(r"run_\d{8}_\d{6}_\d{3}", session.name)
            or not read(session / "survey_config.json").get("asset_survey")
            or read(session / "STATUS.json")["state"] != "passed"):
        parser.error("Expected a completed official asset survey")
    baseline = read(session / "TRAIN_STATUS.json")
    if baseline["state"] != "passed" or len(baseline["completed_scenes"]) != baseline["survey_scenes"]:
        parser.error("The three scene reference models must be complete")
    (session / "updates").mkdir(exist_ok=True)
    raise SystemExit(SurveyUpdates(session).run())
