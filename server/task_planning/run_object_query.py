"""Supervise an unattended object-query benchmark on an idle project GPU."""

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


def atomic(path, contents):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(contents + "\n", encoding="utf-8")
    temporary.replace(path)


def idle_gpu():
    rows = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu", "--format=csv,noheader,nounits",
    ], text=True)
    for row in rows.splitlines():
        index, uuid, device, used, utilization = (value.strip() for value in row.split(","))
        if "RTX 3090" in device and int(used) <= 512 and int(utilization) <= 10:
            return {"index": int(index), "uuid": uuid, "device": device, "memory_before_mib": int(used)}
    raise RuntimeError("No idle RTX 3090 was available")


def execute(args):
    run, root = args.run, args.project
    code, result = run / "code", run / "result"
    venv = root / "envs/rx-vlm/bin/python"
    setup = run.parent / "setup/STATUS.json"
    phase = "waiting for the isolated environment and model snapshot"
    gpu = None

    def publish(state, detail=None):
        atomic(run / "STATUS.json", json.dumps({
            "state": state, "phase": phase, "run_dir": str(run), "gpu": gpu, "worker_pid": os.getpid(),
            "updated_at": datetime.now(timezone.utc).isoformat(), "detail": detail,
        }, indent=2))

    with (run / "run.log").open("a", encoding="utf-8", buffering=1) as log:
        try:
            publish("running")
            atomic(run.parent / "LATEST", str(run))
            for _ in range(240):
                if setup.is_file():
                    status = json.loads(setup.read_text())
                    if status["state"] == "failed":
                        raise RuntimeError(f"Environment setup failed; see {setup.parent / 'setup.log'}")
                    if status["state"] == "passed" and venv.is_file():
                        break
                time.sleep(5)
            else:
                raise TimeoutError("The model snapshot did not become ready within 20 minutes")
            phase = "checking GPU availability"
            publish("running")
            with (run.parent / "gpu.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                gpu = idle_gpu()
                phase = "running Qwen parsing and semantic retrieval"
                publish("running")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"], HF_HUB_OFFLINE="1",
                           HF_HOME=str(root / "cache/hf-vlm"), OMP_NUM_THREADS="4")
                subprocess.run([
                    str(venv), "-u", "-m", "server.task_planning.evaluate_parser",
                    "--config", str(code / "qwen_parser.json"),
                    "--tasks", str(code / "warehouse_commands.jsonl"),
                    "--context", str(code / "warehouse_query_context.json"),
                    "--semantic-memory", str(args.semantic_memory), "--base-manifest", str(args.base_manifest),
                    "--output", str(result), "--top-k", "3",
                ], cwd=code, env=env, stdout=log, stderr=log, check=True)
            report = json.loads((result / "report.json").read_text())
            phase = "benchmark artifacts verified"
            if report["tasks"] != 30 or not all(report["acceptance"].values()):
                phase = "benchmark acceptance criteria were not met"
                publish("failed", {"report": str(result / "report.json"), "acceptance": report["acceptance"], "counts": report["counts"]})
                return 1
            publish("passed", {"report": str(result / "report.json"), "counts": report["counts"]})
            return 0
        except Exception as error:
            traceback.print_exc(file=log)
            publish("failed", str(error))
            return 1


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "project", "semantic-memory", "base-manifest"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    sys.exit(execute(cli.parse_args()))


if __name__ == "__main__":
    main()
