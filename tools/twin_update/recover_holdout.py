"""Revisit the frozen holdout pose and retain completed training observations."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from server.inspection_evaluation.protocol import non_floor_contacts
from server.target_verification.protocol import write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def phase(folder, state, detail):
    write_json(folder / "STATUS.json", {"state": state, "phase": detail, "worker_pid": os.getpid(),
                                       "session": str(folder), "updated_at": datetime.now().astimezone().isoformat()})


def run(source, result):
    try:
        setup = read(source / "setup.json")
        expected = setup["holdout_index"]
        phase(result, "running", "waiting for the prior survey to release Isaac Sim")
        for _ in range(120):
            status = source / "STATUS.json"
            if status.is_file() and read(status)["state"] in ("failed", "passed"):
                break
            time.sleep(3)
        else:
            raise TimeoutError("The original survey still owns the simulator")
        if read(source / "STATUS.json")["state"] != "failed":
            raise RuntimeError("The original survey already completed; use its artifacts")
        recovery = result / "holdout_visit"
        recovery.mkdir()
        override = result / "revisit_setup.json"
        write_json(override, {**setup, "viewpoints": [setup["viewpoints"][expected]], "holdout_index": 0,
                              "preserve_holdout_visibility": True})
        phase(result, "running", "capturing the planned holdout from a fresh simulation start")
        subprocess.run([sys.executable, "-u", Path(__file__).with_name("capture_survey.py"), "--launch",
                        "--session", recovery, "--setup", override], check=True)
        if read(source / "oracle/cases.json") != read(recovery / "oracle/cases.json"):
            raise RuntimeError("Independent trials do not share the same USD intervention definitions")
        shutil.copytree(source / "oracle", result / "oracle")
        indexes = []
        for view in range(len(setup["viewpoints"])):
            acquisition = recovery if view == expected else source
            local_view = 0 if view == expected else view
            for exposure in ("reference", "a", "b", "c", "d"):
                for index in range(setup["samples_per_visit"]):
                    original = acquisition / "captures" / f"view_{local_view:02}" / exposure / f"frame_{index:02}"
                    relative = Path("captures") / f"view_{view:02}" / exposure / original.name
                    captured = read(original / "capture.json")
                    if not captured["rgb_timestamp_ns"] == captured["depth_timestamp_ns"] > captured["request_timestamp_ns"]:
                        raise ValueError("A reused robot frame is stale or not synchronized")
                    dest = result / relative
                    dest.mkdir(parents=True)
                    for name in ("capture.json", "depth.npy", "live_rgb.png"):
                        os.link(original / name, dest / name)
                    indexes.append({"view": view, "exposure": exposure, "frame": index, "path": relative.as_posix(),
                                    "holdout": view == expected, "capture_session": acquisition.name})
        write_json(result / "survey_index.json", {"frames": indexes, "coordinate_frame": "Isaac Sim world",
                   "depth_unit": "m", "depth_convention": "optical z"})
        navigation = read(source / "navigation.json")
        write_json(result / "navigation.json", navigation)
        original_contacts = source / "fixture/fixture_999.response.json"
        contact_data = read(original_contacts).get("contacts") if original_contacts.exists() else None
        if contact_data is not None:
            start_contacts = read(source / "fixture/fixture_001.response.json")["contacts"]
            contact_data = {key: count - start_contacts.get(key, 0) for key, count in contact_data.items()
                            if count > start_contacts.get(key, 0)}
            contact_data = non_floor_contacts(contact_data, read(source / "floor_markings.json"))
        held = read(recovery / "episode_result.json")
        if contact_data or held["contact_by_object"]:
            raise RuntimeError("A non-floor contact was observed during acquisition")
        write_json(result / "episode_result.json", {"state": "passed", "frames": len(indexes),
                   "views": len(setup["viewpoints"]), "heldout_session": recovery.name,
                   "training_session": source.name, "training_contacts_observed": contact_data,
                   "holdout_contact_by_object": held["contact_by_object"],
                   "navigation_path_m": sum(row["feedback_path_length_m"] for row in navigation)})
        phase(result, "passed", "combined survey and recovered holdout verified")
        return 0
    except Exception as error:
        (result / "episode_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        phase(result, "failed", str(error))
        return 1


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument("--session", type=Path, required=True)
    args = cli.parse_args()
    raise SystemExit(run(args.source.resolve(), args.session.resolve()))
