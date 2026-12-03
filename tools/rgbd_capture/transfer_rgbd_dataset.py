"""Transfer a validated survey to its authorized SSH server and verify the received files."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import tarfile


def destination_stats(root):
    hashes = root / "SHA256SUMS"
    files = sorted(path for path in root.rglob("*") if path.is_file())
    indexed = {line.partition("  ")[2] for line in hashes.read_text(encoding="utf-8").splitlines()}
    if indexed != {path.relative_to(root).as_posix() for path in files if path != hashes}:
        raise ValueError("Dataset checksum inventory is incomplete or out of date")
    counts = {kind: sum(path.parent == root / kind for path in files) for kind in ("rgb", "depth", "poses")}
    return files, dict(**counts, bytes=sum(path.stat().st_size for path in files))


def transfer(dataset, host, server_root, receipt):
    if not re.fullmatch(r"(?:[A-Za-z0-9_.-]+@)?[A-Za-z0-9][A-Za-z0-9_.:-]*", host):
        raise ValueError("Enter a configured SSH host or user@host")
    base = PurePosixPath(server_root)
    if not base.is_absolute() or len(base.parts) < 3 or ".." in base.parts:
        raise ValueError("Enter the absolute data root for this project on the server")
    report = json.loads((dataset / "validation_report.json").read_text(encoding="utf-8"))
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if not report["passed"] or report["visual_review"] != "passed" or manifest["mode"] != "survey":
        raise ValueError("Only a validated final survey can be transferred")
    name = dataset.parent.name
    if dataset.name != "survey" or not re.fullmatch(r"map_capture_[0-9_]+", name):
        raise ValueError("Expected a map_capture_<run-id>/survey directory")
    files, stats = destination_stats(dataset)
    if receipt.exists():
        raise FileExistsError(receipt)
    remote = str(base / name)
    script = f"""
set -eu
base={shlex.quote(str(base))}
final={shlex.quote(remote)}
test -d "$base"
test -w "$base"
test ! -e "$final"
tmp=$(mktemp -d "$base/.{name}.XXXXXXXX")
tar -xf - -C "$tmp"
cd "$tmp"
sha256sum --quiet -c SHA256SUMS
rgb=$(find rgb -type f -name '*.png' | wc -l)
depth=$(find depth -type f -name '*.npy' | wc -l)
poses=$(find poses -type f -name '*.json' | wc -l)
bytes=$(find . -type f -printf '%s\\n' | awk '{{s+=$1}} END {{printf "%.0f", s}}')
test "$rgb" -eq {stats["rgb"]}
test "$depth" -eq {stats["depth"]}
test "$poses" -eq {stats["poses"]}
test "$bytes" -eq {stats["bytes"]}
cd "$base"
mv -T --no-clobber "$tmp" "$final"
test ! -e "$tmp"
printf 'verified %s %s %s %s\\n' "$rgb" "$depth" "$poses" "$bytes"
"""
    print(f"Uploading {stats['bytes']} bytes to {host}:{remote}", flush=True)
    with subprocess.Popen(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=12",
                           "-o", "StrictHostKeyChecking=yes", "-o", "ServerAliveInterval=15",
                           "-o", "ServerAliveCountMax=3", "--", host,
                           "sh -c " + shlex.quote(script)], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as connection:
        try:
            with tarfile.open(fileobj=connection.stdin, mode="w|") as archive:
                for file in files:
                    archive.add(file, arcname=file.relative_to(dataset).as_posix(), recursive=False)
            connection.stdin.close()
        except BrokenPipeError as error:
            raise RuntimeError("SSH transfer closed before all data arrived") from error
        reply = connection.stdout.read().decode("utf-8").strip()
        code = connection.wait()
    expected = f"verified {stats['rgb']} {stats['depth']} {stats['poses']} {stats['bytes']}"
    if code != 0 or reply.splitlines()[-1:] != [expected]:
        raise RuntimeError(f"Server verification did not pass, SSH exit code {code}")
    result = dict(passed=True, host=host, remote_path=remote, sha256_verified=True, **stats)
    with receipt.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result, indent=2))
    return result


def update_status(path, state, phase, detail):
    status = json.loads(path.read_text(encoding="utf-8"))
    status.update(state=state, phase=phase, detail=detail, worker_pid=os.getpid(),
                  updated_at=datetime.now().astimezone().isoformat(timespec="seconds"))
    temp = path.with_name("STATUS.transfer.tmp")
    temp.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--host", required=True)
    parser.add_argument("--server-root", required=True)
    parser.add_argument("--receipt", required=True, type=Path)
    parser.add_argument("--status", type=Path)
    args = parser.parse_args()
    if args.status:
        update_status(args.status, "transferring", "uploading survey", "Uploading and verifying on the server.")
    try:
        result = transfer(args.dataset.resolve(), args.host, args.server_root, args.receipt)
    except Exception as error:
        if args.status:
            update_status(args.status, "transfer_failed", "server transfer", str(error))
        raise
    if args.status:
        update_status(args.status, "passed", "server verification complete",
                      f"{result['host']}:{result['remote_path']}; file counts, bytes and SHA-256 verified.")


if __name__ == "__main__":
    main()
