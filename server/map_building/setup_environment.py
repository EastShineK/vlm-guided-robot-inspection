"""Prepare the isolated dependencies for pinned gsplat training."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


def phase(path, state, detail):
    info = {"state": state, "detail": detail, "pid": os.getpid(),
            "updated_at": datetime.now(timezone.utc).isoformat()}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(info, flush=True)


def setup(root, conda, prefix, repo):
    setup_dir = root / "runs/map_building/setup"
    status = setup_dir / "STATUS.json"
    if (prefix / ".vri-gsplat-1.5.3-ready").is_file():
        phase(status, "passed", "Reusing the pinned project environment")
        return
    tools = os.environ.copy()
    tools.update(
        CONDA_PKGS_DIRS=str(root / "cache/conda"),
        PIP_CACHE_DIR=str(root / "cache/pip"),
        PATH=f"{prefix}/bin:{tools['PATH']}",
        CUDA_HOME=str(prefix),
        CPATH=f"{prefix}/targets/x86_64-linux/include",
        LIBRARY_PATH=f"{prefix}/targets/x86_64-linux/lib:{prefix}/lib",
        TORCH_CUDA_ARCH_LIST="8.6",
        MAX_JOBS="6",
        PYTHONUNBUFFERED="1",
    )
    python = str(prefix / "bin/python")
    pip = [python, "-m", "pip"]

    def run(*cmd, cwd=None, overrides=None):
        env = tools | (overrides or {})
        print("+", " ".join(map(str, cmd)), flush=True)
        subprocess.run(cmd, cwd=cwd, env=env, check=True)

    try:
        phase(status, "running", "Creating Python 3.11 / CUDA 12.6.3 prefix")
        action = "install" if (prefix / "conda-meta/history").is_file() else "create"
        run(conda, action, "-y", "--prefix", prefix, "--override-channels",
            "-c", "nvidia/label/cuda-12.6.3", "-c", "conda-forge",
            "python=3.11", "pip", "ninja", "cuda-nvcc", "cuda-cudart-dev", "cuda-cccl")
        run(prefix / "bin/nvcc", "--version")
        phase(status, "running", "Installing PyTorch CUDA 12.6 wheels")
        run(*pip, "install", "setuptools<81", "wheel", "packaging")
        run(*pip, "install", "torch==2.7.1", "torchvision==0.22.1",
            "--index-url", "https://download.pytorch.org/whl/cu126")
        phase(status, "running", "Preparing the pinned gsplat trainer")
        if not repo.exists():
            run("git", "clone", "--depth", "1", "--branch", "v1.5.3", "--recurse-submodules",
                "--shallow-submodules", "https://github.com/nerfstudio-project/gsplat.git", repo)
        commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "v1.5.3^{commit}"], text=True).strip()
        current = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
        if commit != current:
            raise ValueError(f"Existing gsplat checkout is not v1.5.3: {repo}")
        (setup_dir / "gsplat_commit.txt").write_text(commit + "\n", encoding="utf-8")
        constraints = setup_dir / "constraints.txt"
        constraints.write_text("numpy==1.26.4\nopencv-python==4.11.0.86\ntorchmetrics==1.7.1\n",
                               encoding="utf-8")
        run(*pip, "install", "-c", constraints, "-r", repo / "examples/requirements.txt", "--no-build-isolation")
        # Keep the gsplat CUDA build in the per-project Torch cache when the GPU probe runs.
        run(*pip, "install", "-e", ".", "--no-build-isolation", cwd=repo, overrides={"BUILD_NO_CUDA": "1"})
        run(*pip, "check")
        with (setup_dir / "pip-freeze.txt").open("w", encoding="utf-8") as output:
            subprocess.run([*pip, "freeze"], env=tools, stdout=output, check=True)
        with (setup_dir / "conda-explicit.txt").open("w", encoding="utf-8") as output:
            subprocess.run([conda, "list", "--prefix", prefix, "--explicit"], env=tools, stdout=output, check=True)
        (prefix / ".vri-gsplat-1.5.3-ready").write_text(commit + "\n", encoding="utf-8")
        phase(status, "passed", "Dependencies installed. Real CUDA rasterization is tested by the training run.")
    except Exception as error:
        phase(status, "failed", str(error))
        raise


if __name__ == "__main__":
    setup(*(Path(value) for value in sys.argv[1:]))
