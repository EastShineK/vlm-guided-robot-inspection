"""Supervise detached local trials and server-side scoring."""

import argparse
from datetime import datetime
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from server.inspection_evaluation.protocol import METHODS, PORT
from server.target_verification.protocol import call, write_json
from tools.inspection_evaluation.freeze_protocol import freeze
from tools.target_verification.run_episode import open_tunnel, read


SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10"]
SOURCES = (
    "server/feature_extraction", "server/inspection_evaluation", "server/map_building",
    "server/target_verification", "server/task_planning", "tools/inspection_evaluation",
    "tools/active_reobservation", "tools/target_verification", "tools/object_query", "tools/rgbd_capture",
    "configs/active_reobservation", "configs/object_query", "configs/target_verification",
    "configs/semantic_memory", "configs/capture", "configs/nav2",
    "ros2_ws/src/inspection_navigation", "ros2_ws/src/rgbd_capture",
)


def ssh_host(value):
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:@[A-Za-z0-9_][A-Za-z0-9_.-]*)?", value):
        raise argparse.ArgumentTypeError("Use an OpenSSH host alias or user@host")
    return value


def remote_path(value):
    value = value.rstrip("/")
    if (not re.fullmatch(r"/[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*", value)
            or any(part in (".", "..") for part in value.split("/"))):
        raise argparse.ArgumentTypeError("Use an absolute server path without spaces or dot segments")
    return value


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def snapshot(session):
    source = session / "source"
    hashes = {}
    for directory in SOURCES:
        for path in (ROOT / directory).rglob("*"):
            if path.is_file() and path.suffix in (".py", ".json", ".yaml", ".sh") and "__pycache__" not in path.parts:
                relative = path.relative_to(ROOT)
                destination = source / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                data = path.read_bytes()
                if path.suffix == ".sh":
                    data = data.replace(b"\r\n", b"\n")
                destination.write_bytes(data)
                hashes[relative.as_posix()] = hashlib.sha256(data).hexdigest()
    write_json(session / "source_hashes.json", hashes)
    return source


class Benchmark:
    def __init__(self, session, settings):
        self.session = session
        self.settings = settings
        self.remote_root = f"{settings.project_root}/runs/inspection_evaluation"
        self.remote = f"{self.remote_root}/{session.name}"
        self.connection = {"server": settings.server, "port": PORT}
        self.done = 0
        self.total = 42 * len(METHODS)
        self.current = None
        self.remote_owned = False

    def ssh(self, command):
        return subprocess.run(["ssh", *SSH_OPTIONS, self.settings.server, command], check=True, timeout=120)

    def scp(self, source, target, *options):
        subprocess.run(["scp", "-q", *SSH_OPTIONS, *options, str(source), str(target)], check=True, timeout=300)

    def status(self, state, phase, detail=None):
        write_json(self.session / "STATUS.json", {
            "state": state, "phase": phase, "detail": detail, "worker_pid": os.getpid(),
            "updated_at": datetime.now().astimezone().isoformat(), "completed_trials": self.done,
            "total_trials": self.total, "current": self.current, "session": str(self.session),
        })

    def stage_service(self, source):
        archive = self.session / "server_source.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
            for folder in ("server", "tools/inspection_evaluation"):
                for path in (source / folder).rglob("*"):
                    if path.is_file():
                        bundle.write(path, path.relative_to(source))
            for name, parent in (("qwen_parser.json", "object_query"), ("qwen_verifier.json", "target_verification"),
                                 ("open_vocab_small_v1.json", "semantic_memory")):
                bundle.write(source / "configs" / parent / name, "configs/" + name)
        self.ssh(f"mkdir -p {self.remote_root} && mkdir {self.remote} && mkdir {self.remote}/source {self.remote}/configs")
        self.remote_owned = True
        self.scp(archive, f"{self.settings.server}:{self.remote}/server_source.zip")
        self.ssh(f"cd {self.remote}/source && /usr/bin/python3 -m zipfile -e ../server_source.zip ."
                 f" && mv configs/*.json ../configs/ && bash tools/inspection_evaluation/start_service.sh"
                 f" {self.remote} {self.settings.project_root} {self.settings.base_manifest}"
                 f" {self.settings.semantic_memory} {self.settings.survey_capture}")

    def wait_for_service(self):
        tunnel = open_tunnel(self.session, self.connection)
        try:
            for attempt in range(180):
                if tunnel.poll() is not None:
                    raise RuntimeError("The evaluation SSH tunnel exited")
                if attempt % 10 == 0:
                    self.ssh(f"tmux has-session -t =vri-inspection-{self.session.name} || "
                             f"{{ tail -n 30 {self.remote}/service.log; exit 1; }}")
                try:
                    code, health = call(PORT, "/health", timeout=2)
                except (OSError, ValueError):
                    pass
                else:
                    if code == 200 and health.get("backend") == "qwen":
                        write_json(self.session / "service_health.json", health)
                        return
                time.sleep(2)
            raise TimeoutError(f"Vision service did not start. See {self.remote}/service.log")
        finally:
            if tunnel.poll() is None:
                tunnel.terminate()
                tunnel.wait(timeout=5)

    def trial(self, source, task, method, policy, seed_config, oracle):
        parent = self.session / "episodes" / task["id"] / method
        parent.mkdir(parents=True)
        self.current = {"id": task["id"], "method": method, "split": task["split"], "trial_folder": str(parent)}
        stable = {"id": task["id"], "method": method, "split": task["split"], "category": task["category"]}
        attempts = []
        for number in (1, 2):
            attempt = parent / f"attempt_{number}"
            attempt.mkdir()
            self.current["attempt"] = str(attempt)
            self.status("running", "launching Isaac Sim and Nav2")
            trial = {"public": task, "method": method, "policy": policy, "seed_config": seed_config}
            write_json(attempt / "episode_request.json", {"connection": self.connection, "trial": trial})
            if method == "usd_oracle":
                write_json(attempt / "oracle_baseline.json", oracle)
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(
                str(source / "ros2_ws/src" / package) for package in ("rgbd_capture", "inspection_navigation")))
            env.pop("VRI_WAREHOUSE_FIXTURE", None)
            started = time.monotonic()
            with (attempt / "launcher.log").open("wb") as log:
                process = subprocess.run([sys.executable, "-u", source / "tools/inspection_evaluation/run_trial.py", attempt],
                                         stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
            elapsed = time.monotonic() - started
            result_path = attempt / "episode_result.json"
            if result_path.is_file():
                result = read(result_path)
            else:
                failure_log = attempt / "scene_job_error.txt"
                detail = failure_log.read_text(encoding="utf-8") if failure_log.is_file() else "No result was emitted"
                result = {"state": "failed", "terminal": "system_timeout" if "timed out" in detail else "system_crash",
                          "error": detail}
            attempts.append({"path": attempt.name, "exit_code": process.returncode, "status": result["state"],
                             "elapsed_sec": elapsed, "terminal": result["terminal"]})
            # Preserve both attempts and retry only when mission evidence was never acquired.
            if result["state"] != "failed" or (attempt / "retrieval.json").is_file() or (attempt / "arrival_view").exists():
                break
        write_json(parent / "summary.json", {**result, **stable, "attempts": attempts, "evidence": attempt.name,
                                            "wall_time_sec": result.get("wall_time_sec", elapsed)})
        self.done += 1
        return result["state"]

    def score(self, split):
        self.status("running", f"uploading {split} trial metadata and scoring on the server")
        archive = self.session / f"scoring_{split}.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as bundle:
            for path in (self.session / "frozen").iterdir():
                bundle.write(path, path.relative_to(self.session))
            for path in (self.session / "episodes").glob("*/*/summary.json"):
                bundle.write(path, path.relative_to(self.session))
        self.scp(archive, f"{self.settings.server}:{self.remote}/scoring_{split}.zip")
        py = f"{self.settings.project_root}/envs/rx-vlm/bin/python"
        self.ssh(f"cd {self.remote}/source && mkdir -p ../scoring_{split} && "
                 f"/usr/bin/python3 -m zipfile -e ../scoring_{split}.zip ../scoring_{split} && "
                 f"{py} -m server.inspection_evaluation.aggregate --run ../scoring_{split} --output ../results_{split}")
        self.scp(f"{self.settings.server}:{self.remote}/results_{split}", self.session, "-r")
        result = read(self.session / f"results_{split}/report.json")
        if split not in result or any(method not in result[split]["methods"] for method in METHODS):
            raise RuntimeError("Server report is missing paired trials")
        return result[split]

    def run(self, catalog):
        try:
            self.status("running", "freezing protocol and source")
            frozen = self.session / "frozen"
            freeze(catalog, frozen)
            source = snapshot(self.session)
            self.status("running", "starting server models")
            self.stage_service(source)
            self.wait_for_service()
            policy = read(source / "configs/active_reobservation/warehouse_scenarios.json")["policy"]
            tasks = jsonl(frozen / "public_tasks.jsonl")
            oracles = {row["id"]: row for row in jsonl(frozen / "oracle_ground_truth.jsonl")}
            seeds = read(frozen / "episode_seeds.json")
            for split in ("development", "final"):
                infrastructure_failures = 0
                selected = [row for row in tasks if row["split"] == split]
                if split == "development":
                    selected.sort(key=lambda row: row["id"] != "occluded_01")
                for index, task in enumerate(selected):
                    methods = list(METHODS)
                    offset = index % len(methods)
                    methods = methods[offset:] + methods[:offset]
                    if split == "development" and task["id"] == "occluded_01":
                        priority = ["semantic_gs", "keyframe_reobserve", "usd_oracle"]
                        methods = priority + [method for method in methods if method not in priority]
                    for method in methods:
                        oracle = oracles[task["id"]] if method == "usd_oracle" else None
                        state = self.trial(source, task, method, policy, seeds[task["id"]], oracle)
                        infrastructure_failures = infrastructure_failures + 1 if state == "failed" else 0
                        if infrastructure_failures >= len(METHODS):
                            raise RuntimeError("Seven consecutive infrastructure failures; see retained trials")
                    if split == "development" and task["id"] == "occluded_01":
                        self.verify_smoke_trial(task["id"])
                data = self.score(split)
                if split == "development":
                    self.verify_coverage(data, split)
            self.verify_coverage(data, "final")
            self.status("passed", "paired reports and plots saved", str(self.session / "results_final/report.json"))
            return 0
        except Exception as error:
            (self.session / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            self.status("failed", "benchmark stopped", str(error))
            return 1
        finally:
            if self.remote_owned:
                try:
                    self.ssh(f"touch {self.remote}/stop.request")
                except Exception as error:
                    (self.session / "cleanup_error.txt").write_text(str(error), encoding="utf-8")

    def verify_coverage(self, data, split):
        methods = data["methods"]
        checks = {
            "oracle_arrives": methods["usd_oracle"]["task_success"] > 0,
            "object_map_checks_live_evidence": methods["object_map"]["verification_trials"] > 0,
            "gaussian_reference_rendered": methods["semantic_gs"]["gaussian_render_trials"] > 0,
            "gaussian_reobservation_checked": methods["semantic_gs"]["reobservation_verification_trials"] > 0,
            "keyframe_reobservation_checked": methods["keyframe_reobserve"]["reobservation_verification_trials"] > 0,
            "dynamic_fixture_triggered": methods["usd_oracle"]["dynamic_obstacle_trials"] > 0,
        }
        write_json(self.session / f"coverage_{split}.json", checks)
        if not all(checks.values()):
            failed = ", ".join(key for key, ok in checks.items() if not ok)
            raise RuntimeError(f"{split} trial results were saved but evidence coverage is incomplete: {failed}")

    def verify_smoke_trial(self, task_id):
        folder = self.session / "episodes" / task_id
        rows = {method: read(folder / method / "summary.json")
                for method in ("semantic_gs", "keyframe_reobserve", "usd_oracle")}
        checks = {
            "oracle_arrives": rows["usd_oracle"]["terminal"] == "oracle_arrived"
            and rows["usd_oracle"]["contact_reports"] == 0,
            "gaussian_verifies": bool(rows["semantic_gs"].get("verification")),
            "gaussian_renders": bool(rows["semantic_gs"].get("render_seconds")),
            "keyframe_verifies": bool(rows["keyframe_reobserve"].get("verification")),
        }
        write_json(self.session / "smoke_coverage.json", checks)
        if not all(checks.values()):
            raise RuntimeError("The first paired smoke trial did not exercise the core methods; see smoke_coverage.json")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("session", type=Path)
    cli.add_argument("--catalog", type=Path, required=True)
    cli.add_argument("--server", type=ssh_host, required=True)
    for name in ("project-root", "base-manifest", "semantic-memory", "survey-capture"):
        cli.add_argument(f"--{name}", type=remote_path, required=True)
    args = cli.parse_args()
    session = args.session.resolve()
    if (session.parent != (ROOT / "local_runs/inspection_evaluation").resolve()
            or not re.fullmatch(r"run_\d{8}_\d{6}_\d{3}", session.name) or (session / "STATUS.json").exists()):
        cli.error("Expected a new inspection-evaluation session")
    with (session.parent / "evaluation.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        sys.exit(Benchmark(session, args).run(args.catalog.resolve()))
