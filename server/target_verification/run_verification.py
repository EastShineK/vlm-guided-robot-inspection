"""Hold the loopback model service for offline evaluation and one live episode."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from server.task_planning.run_object_query import idle_gpu
from .protocol import call, write_json


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--project", type=Path, required=True)
    cli.add_argument("--semantic-memory", type=Path, required=True)
    cli.add_argument("--base-manifest", type=Path, required=True)
    cli.add_argument("--capture", type=Path, required=True)
    cli.add_argument("--tasks", type=Path, required=True)
    cli.add_argument("--port", type=int, default=8010)
    args = cli.parse_args()
    run, root = args.run, args.project
    code = run / "code"
    phase, gpu = "selecting idle GPU", None
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HOME=str(root / "cache/hf-vlm"), OMP_NUM_THREADS="4")
    python = root / "envs/rx-vlm/bin/python"

    def status(state, detail=None):
        write_json(run / "STATUS.json", {
            "state": state, "phase": phase, "gpu": gpu, "run_dir": str(run), "port": args.port,
            "detail": detail, "updated_at": datetime.now(timezone.utc).isoformat(), "worker_pid": os.getpid(),
        })

    try:
        with (run.parent / "gpu.lock").open("a") as lock, (run / "service.log").open("w", encoding="utf-8") as logs:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            status("running")
            (run.parent / "LATEST").write_text(str(run) + "\n", encoding="utf-8")
            gpu = idle_gpu()
            env["CUDA_VISIBLE_DEVICES"] = gpu["uuid"]
            phase = "loading verification model"
            status("running")
            service = subprocess.Popen([
                str(python), "-u", "-m", "server.target_verification.serve", "--port", str(args.port),
                "--config", str(code / "qwen_verifier.json"), "--semantic-memory", str(args.semantic_memory),
                "--base-manifest", str(args.base_manifest),
            ], cwd=code, env=env, stdout=logs, stderr=logs)
            try:
                for _ in range(75):
                    if service.poll() is not None:
                        raise RuntimeError("Verification service exited during startup")
                    try:
                        http, health = call(args.port, "/health", timeout=1)
                        if http == 200 and health["backend"] == "qwen":
                            break
                    except (OSError, ValueError):
                        pass
                    time.sleep(2)
                else:
                    raise TimeoutError("Verification service did not report ready")
                phase = "evaluating 30 labeled images"
                status("running")
                with (run / "evaluation.log").open("w", encoding="utf-8") as evaluation_log:
                    subprocess.run([
                        str(python), "-u", "-m", "server.target_verification.evaluate",
                        "--port", str(args.port), "--fixtures", str(code / "warehouse_cases.jsonl"),
                        "--capture", str(args.capture), "--tasks", str(args.tasks),
                        "--output", str(run / "evaluation"),
                    ], cwd=code, env=env, stdout=evaluation_log, stderr=evaluation_log, check=True, timeout=1200)
                report = json.loads((run / "evaluation/report.json").read_text())
                phase = "offline evaluation complete; loopback server ready for live image"
                status("offline_ready", report)
                until = time.monotonic() + 45 * 60
                while not (run / "episode_receipt.json").is_file() and time.monotonic() < until:
                    if service.poll() is not None:
                        raise RuntimeError("Verification service exited before the live episode")
                    time.sleep(2)
                receipt_file = run / "episode_receipt.json"
                if not receipt_file.is_file():
                    phase = "offline complete; service window expired"
                    status("offline_ready", report)
                    return 0
                receipt = json.loads(receipt_file.read_text())
                phase = "offline and live episode evaluated"
                status("passed" if receipt["state"] == "passed" else "failed", {"offline": report, "episode": receipt})
                return 0 if receipt["state"] == "passed" else 1
            finally:
                if service.poll() is None:
                    service.terminate()
                    try:
                        service.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        service.kill()
                        service.wait()
    except Exception as error:
        (run / "job_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        status("failed", str(error))
        return 1


if __name__ == "__main__":
    sys.exit(main())
