"""Read deployment settings for the twin update workers."""

import os
from pathlib import Path, PurePosixPath
import re
import subprocess


ROOT = Path(__file__).resolve().parents[2]
SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=8"]


def server_path(name):
    value = os.environ.get(f"VRI_TWIN_{name}", "").rstrip("/")
    if not re.fullmatch(r"/[A-Za-z0-9._/-]+", value) or ".." in PurePosixPath(value).parts:
        raise ValueError(f"Set VRI_TWIN_{name} to an absolute Linux path without spaces")
    return value


class Server:
    def __init__(self, run_id, experiment, *, require_base=True):
        self.host = os.environ.get("VRI_TWIN_SERVER", "")
        if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:@[A-Za-z0-9_][A-Za-z0-9_.-]*)?", self.host):
            raise ValueError("Set VRI_TWIN_SERVER to an SSH host alias or user@host")
        if not re.fullmatch(r"run_\d{8}_\d{6}_\d{3}", run_id):
            raise ValueError("Expected a run ID in the form run_YYYYMMDD_HHMMSS_mmm")
        self.project = server_path("PROJECT_ROOT")
        if require_base:
            self.base = server_path("BASE_MANIFEST")
            self.memory = server_path("SEMANTIC_MEMORY")
        self.runs = f"{self.project}/runs/{experiment}"
        self.run = f"{self.runs}/{run_id}"

    def ssh(self, command, *, timeout=150, **kwargs):
        return subprocess.run(["ssh", *SSH_OPTIONS, self.host, command], check=True, timeout=timeout, **kwargs)

    def copy(self, source, target, *options, timeout=450):
        subprocess.run(["scp", "-q", *SSH_OPTIONS, *options, str(source), str(target)], check=True, timeout=timeout)
