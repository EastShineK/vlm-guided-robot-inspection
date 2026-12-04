"""Supervise a detached semantic memory run and persist its startup and exit state."""

import argparse
import contextlib
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def save(path, value):
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(value + "\n", encoding="utf-8")
    temporary.replace(path)


def execute(run, project, capture, gs_manifest):
    env_python = project / "envs/rx-perception/bin/python"
    output = run / "result"
    code = run / "code"
    phase = "initializing"
    gpu = None
    status = run / "STATUS.json"
    with (run / "run.log").open("a", encoding="utf-8", buffering=1) as log:
        def publish(state, detail=None):
            save(status, json.dumps({
                "state": state, "phase": phase, "detail": detail, "run_dir": str(run),
                "worker_pid": os.getpid(), "gpu": gpu, "updated_at": datetime.now(timezone.utc).isoformat(),
            }, indent=2))

        try:
            publish("running")
            save(run.parent / "LATEST", str(run))
            phase = "verifying Step 05 dataset files"
            publish("running")
            subprocess.run(["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=capture, stdout=log, stderr=log, check=True)
            setup = run.parent / "setup/STATUS.json"
            phase = "waiting for environment"
            publish("running")
            for _ in range(240):
                if setup.is_file():
                    current = json.loads(setup.read_text())
                    if current["state"] == "failed":
                        raise RuntimeError(f"Model or environment setup failed. See {setup.parent / 'setup.log'}")
                    if current["state"] == "passed":
                        break
                time.sleep(5)
            else:
                raise TimeoutError(f"Setup did not finish. See {setup.parent / 'setup.log'}")

            phase = "checking idle GPU"
            publish("running")
            with contextlib.ExitStack() as resources:
                for _ in range(40):
                    rows = subprocess.check_output([
                        "nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ], text=True).splitlines()
                    for row in rows:
                        index, uuid, name, memory, utilization = (item.strip() for item in row.split(","))
                        if "RTX 3090" not in name or int(memory) > 512 or int(utilization) > 10:
                            continue
                        lock = (run.parent / f"{uuid}.lock").open("a")
                        try:
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            lock.close()
                            continue
                        resources.enter_context(lock)
                        gpu = {"index": int(index), "uuid": uuid, "device": name, "memory_before_mib": int(memory)}
                        break
                    if gpu:
                        break
                    time.sleep(15)
                if not gpu:
                    raise RuntimeError("No idle RTX 3090 was available within ten minutes")
                phase = "running semantic memory pipeline"
                publish("running")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"], HF_HUB_OFFLINE="1",
                           HF_HOME=str(project / "cache/hf-semantic-memory"), OMP_NUM_THREADS="4")
                subprocess.run([
                    str(env_python), "-u", "-m", "server.feature_extraction.build_semantic_memory",
                    "--capture", str(capture), "--gs-manifest", str(gs_manifest),
                    "--config", str(code / "open_vocab_small_v1.json"),
                    "--evaluation", str(code / "evaluation_small_v1.json"), "--output", str(output),
                ], cwd=code, env=env, stdout=log, stderr=log, check=True)
            summary = json.loads((output / "run_summary.json").read_text())
            report = json.loads((output / "evaluation/report.json").read_text())
            if not summary["assigned_gaussians"] or not summary["cluster_count"] or not 6 <= report["references"] <= 10:
                raise RuntimeError("Missing Gaussian assignments, clusters or holdout results")
            phase = "artifacts and holdout evaluation saved"
            publish("passed", summary)
            return 0
        except BaseException as error:
            traceback.print_exc(file=log)
            publish("failed", str(error))
            return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("run", "project", "capture", "gs-manifest"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    args = parser.parse_args()
    sys.exit(execute(args.run, args.project, args.capture, args.gs_manifest))


if __name__ == "__main__":
    main()
