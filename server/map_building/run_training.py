"""Convert a validated RGB-D capture and run smoke and full 3DGS training."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import traceback


HERE = Path(__file__).resolve().parent


class Job:
    def __init__(self, root, folder, dataset):
        self.root, self.folder, self.dataset = root, folder, dataset
        self.phase = "source validation"
        self.gpu = None
        self.env = os.environ.copy()
        self.prefix = root / "envs/rx-gs"
        self.gsplatrepo = root / "external/gsplat"
        self.python = self.prefix / "bin/python"
        self.env.update(
            PATH=f"{self.prefix}/bin:{self.env['PATH']}",
            CUDA_HOME=str(self.prefix),
            CPATH=f"{self.prefix}/targets/x86_64-linux/include",
            LIBRARY_PATH=f"{self.prefix}/targets/x86_64-linux/lib:{self.prefix}/lib",
            TORCH_CUDA_ARCH_LIST="8.6",
            TORCH_EXTENSIONS_DIR=str(root / "cache/torch_extensions"),
            TORCH_HOME=str(root / "cache/torch"),
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            PYTHONUNBUFFERED="1",
            MPLBACKEND="Agg",
            MAX_JOBS="6",
            OMP_NUM_THREADS="4",
            MKL_NUM_THREADS="4",
        )

    def status(self, state, detail=""):
        record = dict(state=state, phase=self.phase, detail=detail, worker_pid=os.getpid(),
                      run_dir=str(self.folder), source=str(self.dataset), gpu=self.gpu,
                      updated_at=datetime.now(timezone.utc).isoformat())
        temp = self.folder / "STATUS.tmp"
        temp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        temp.replace(self.folder / "STATUS.json")
        print(json.dumps(record), flush=True)

    def step(self, label, args, *, cwd=None, timeout=1800, training=None):
        log = self.folder / (label + ".log")
        deadline = time.monotonic() + timeout
        optimization_started = False
        with log.open("xb") as output:
            process = subprocess.Popen(args, stdout=output, stderr=subprocess.STDOUT,
                                       cwd=cwd, env=self.env, start_new_session=True)
            try:
                while process.poll() is None:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"{label} timed out. See {log}")
                    if training and not optimization_started:
                        with log.open("rb") as saved:
                            saved.seek(max(0, log.stat().st_size - 32768))
                            optimization_started = b"loss=" in saved.read()
                        if optimization_started:
                            self.phase = f"{training} optimizing"
                            self.status("running", f"First training loss observed. See {log.name}")
                    time.sleep(2)
                if process.returncode:
                    raise RuntimeError(f"{label} exited with code {process.returncode}. See {log}")
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(20)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()

    def wait_environment(self):
        setup = self.root / "runs/map_building/setup/STATUS.json"
        self.phase = "waiting for dependencies"
        self.status("running", f"Environment installation status: {setup}")
        until = time.monotonic() + 3600
        while time.monotonic() < until:
            if setup.exists():
                current = json.loads(setup.read_text(encoding="utf-8"))
                if current["state"] == "failed":
                    raise RuntimeError(f"Dependency setup failed: {current['detail']}")
                if current["state"] == "passed":
                    if not self.python.is_file():
                        raise RuntimeError("Setup reported passed without the Python executable")
                    return
            time.sleep(8)
        raise TimeoutError(f"Environment setup did not finish. See {setup}")

    def select_gpu(self):
        self.phase = "checking available GPU"
        self.status("running")
        until = time.monotonic() + 600
        while time.monotonic() < until:
            rows = subprocess.check_output([
                "nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ], text=True)
            for row in rows.splitlines():
                index, uuid, device, memory, utilization = [v.strip() for v in row.split(",")]
                if "RTX 3090" in device and int(memory) <= 512 and int(utilization) <= 10:
                    self.gpu = dict(index=int(index), uuid=uuid, device=device, memory_before_mib=int(memory))
                    self.env["CUDA_VISIBLE_DEVICES"] = uuid
                    return
            time.sleep(15)
        raise RuntimeError("No idle RTX 3090 was available within ten minutes")

    def execute(self, existing_smoke):
        self.status("running")
        self.step("source_checksum", ["sha256sum", "-c", "--quiet", "SHA256SUMS"], cwd=self.dataset)
        self.wait_environment()
        for mode, steps, point_cap in (("smoke", 1000, 50000), ("full", 12000, 200000)):
            colmap = self.folder / f"{mode}_colmap"
            output = self.folder / mode
            self.phase = f"{mode} COLMAP conversion"
            self.status("running")
            args = [self.python, HERE / "convert_isaac_capture.py", "--input", self.dataset,
                    "--output", colmap, "--depth-init-points", str(point_cap)]
            if mode == "smoke" and existing_smoke:
                metadata = existing_smoke / "rx_metadata"
                manifest_copy = metadata / "source_manifest.json"
                report = json.loads((metadata / "transform_report.json").read_text(encoding="utf-8"))
                if (not report["passed"] or report["images"] != 84
                        or manifest_copy.read_bytes() != (self.dataset / "manifest.json").read_bytes()):
                    raise ValueError("The existing smoke model does not match the validated source")
                shutil.copytree(existing_smoke, colmap)
                self.step("smoke_binary", [self.python, HERE / "colmap_binary.py", colmap / "sparse/0"])
            elif mode == "smoke":
                args += ["--max-frames", "84"]
                self.step("smoke_conversion", args)
            else:
                self.step("full_conversion", args)
            self.select_gpu()
            self.phase = f"{mode} CUDA probe and trainer load"
            self.status("running")
            self.step(f"{mode}_train", [self.python, HERE / "train_capture.py", "--gsplat-repo", self.gsplatrepo,
                                       "--data", colmap, "--output", output, "--mode", mode, "--steps", str(steps)],
                      timeout=14400, training=mode)
            report = json.loads((output / "model_manifest.json").read_text(encoding="utf-8"))
            if not report["passed"]:
                raise RuntimeError(f"{mode} did not pass its output checks")
        self.phase = "training and verification complete"
        self.status("passed", "Inspect full/model_manifest.json, full/renders, full/ckpts and full/ply.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--reuse-smoke-colmap", type=Path)
    args = parser.parse_args()
    root, folder, dataset = (path.resolve() for path in (args.root, args.run_dir, args.source))
    runs = root / "runs/map_building"
    runs.mkdir(parents=True, exist_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    job = Job(root, folder, dataset)
    with (runs / "train.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            job.execute(args.reuse_smoke_colmap)
            return 0
        except Exception as error:
            traceback.print_exc()
            job.status("failed", str(error))
            return 1


if __name__ == "__main__":
    sys.exit(main())
