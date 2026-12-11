"""Transfer the reference observations and train each survey scene on the server."""

import argparse
import json
from pathlib import Path
import re
import time
import traceback
from zipfile import ZIP_DEFLATED, ZipFile

from process_job import ROOT, read
from quality_transfer import SurveyJob


def archive_baseline(scene, archive):
    manifest = read(scene / "sensor_manifest.json")
    frames = [row for row in manifest["frames"] if row["case"] in ("reference", "capture0")]
    if {row["split"] for row in frames} != {"train", "test"}:
        raise ValueError(f"Expected independent RGB-D camera poses for {scene.name}")
    manifest["frames"] = frames
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=1) as bundle:
        bundle.writestr("sensor_manifest.json", json.dumps(manifest))
        for row in frames:
            if not re.fullmatch(r"(?:context|trial\d{2})_\d{3}_(?:reference|capture0)", row["id"]):
                raise ValueError(f"Unexpected sensor frame identifier in {scene.name}")
            for name in ("rgb.png", "depth.npy"):
                path = Path("frames") / row["id"] / name
                bundle.write(scene / path, path.as_posix())


class BaselineCampaign(SurveyJob):
    def __init__(self, session, completed_only=False):
        super().__init__(session, "twin_multi_scene")
        self.scenes = [scene["id"] for scene in read(session / "survey_config.json")["scenes"]]
        if any(not re.fullmatch(r"[a-z_]+", scene) for scene in self.scenes):
            raise ValueError("Unexpected survey scene name")
        self.selected = self.scenes
        if completed_only:
            validated = set(read(session / "STATUS.json").get("completed_scenes", []))
            self.selected = [scene for scene in self.scenes if scene in validated]
            if not self.selected:
                raise ValueError("No scene completed capture validation")
        self.completed = [scene for scene in self.selected if (session / "baseline" / scene / "report.json").is_file()]

    def report(self, state, phase, extra=None):
        fields = {"completed_scenes": list(self.completed), "planned_scenes": len(self.selected),
                  "survey_scenes": len(self.scenes), **(extra or {})}
        for attempt in range(15):
            try:
                self.update(state, phase, fields)
                return
            except PermissionError:
                if attempt == 14:
                    raise
                time.sleep(.04 * (attempt + 1))

    def train(self, scene):
        remote_scene = SurveyJob(self.session, "twin_multi_scene")
        remote_scene.remote = f"{self.remote}/{scene}"
        server = remote_scene.remote
        self.output(f"mkdir -p {server}")
        current = remote_scene.remote_state("result/STATUS.json", "baseline")
        live_source = self.output(f"tmux list-panes -t '=vri-twin-quality-{scene}-baseline' "
                          "-F '#{pane_current_path}' 2>/dev/null || true")
        if current.get("state") != "passed" and live_source != f"{self.remote}/source":
            if current:
                raise RuntimeError(f"The previous optimizer for {scene} exited without a finished report")
            archive = self.session / f"baseline_{scene}.zip"
            self.report("running", "packing reference RGB-D", {"scene": scene})
            archive_baseline(self.session / "sensor" / scene, archive)
            self.report("running", "transferring reference RGB-D", {"scene": scene})
            self.output(f"mkdir -p {server}/input")
            remote_scene.transfer(archive, "input")
            self.report("running", "starting server reference optimizer", {"scene": scene})
            self.launch_survey(f"{self.remote}/source", server, "baseline")
        for _ in range(7200):
            trainer = remote_scene.remote_state("result/STATUS.json", "baseline")
            if trainer.get("state") == "passed":
                result = self.session / "baseline" / scene
                result.mkdir(parents=True, exist_ok=True)
                temporary = result / "report.download.json"
                self.download(f"{server}/result/report.json", temporary)
                self.download(f"{server}/result/comparisons", result, "-r")
                temporary.replace(result / "report.json")
                self.completed.append(scene)
                return
            if trainer.get("state") == "failed":
                raise RuntimeError(trainer["detail"])
            if trainer:
                self.report("running", trainer["phase"], {"scene": scene, "trainer": trainer})
            time.sleep(12)
        raise TimeoutError(f"The reference trainer did not report a final state for {scene}")

    def run(self, wait_for_capture=False):
        try:
            if wait_for_capture:
                self.report("running", "waiting for capture validation before server training")
                capture_path = self.session / "STATUS.json"
                for _ in range(3600):
                    capture = read(capture_path) if capture_path.is_file() else {}
                    state = capture.get("state")
                    if state == "passed":
                        break
                    if state in ("failed", "review_required"):
                        self.report(state, "capture ended before reference training", {"capture": capture})
                        return 2
                    time.sleep(10)
                else:
                    raise TimeoutError("The asset survey did not publish a final state")
            self.report("running", "staging the multi-scene reference trainer")
            self.output(f"mkdir -p {self.remote}/source")
            staged = self.output(f"if test -f {self.remote}/source/server/twin_update/train_survey_baseline.py; then echo ready; fi")
            if staged != "ready":
                self.transfer(self.archive_source(), "source")
            for scene in self.selected:
                if scene not in self.completed:
                    self.train(scene)
            self.report("passed", "all reference reports and comparison images downloaded")
            return 0
        except Exception as error:
            (self.session / "baseline_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            self.report("failed", "multi-scene reference training stopped", {"detail": str(error)})
            return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--wait-for-capture", action="store_true")
    selection.add_argument("--completed-scenes", action="store_true")
    args = parser.parse_args()
    session = args.session.resolve()
    if (session.parent != (ROOT / "local_runs/twin_multi_scene").resolve()
            or not re.fullmatch(r"run_\d{8}_\d{6}_\d{3}", session.name)
            or not session.is_dir()
            or (not args.wait_for_capture and read(session / "STATUS.json")["state"] not in (
                {"passed", "review_required"} if args.completed_scenes else {"passed"}))):
        parser.error("Expected a completed multi-scene capture run")
    raise SystemExit(BaselineCampaign(session, args.completed_scenes).run(args.wait_for_capture))
