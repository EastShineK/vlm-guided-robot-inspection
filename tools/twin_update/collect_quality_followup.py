"""Collect new background and independent update observations in the warehouse."""

import argparse
from collections import Counter
from datetime import datetime
import os
from pathlib import Path
import shutil
import time
import traceback

from complete_driven_survey import MANIFEST, ORACLE, camera_position, launch_supplement, supplemental_observations
from process_job import ROOT, read
from server.target_verification.protocol import write_json


CONFIG = ROOT / "configs/twin_update/warehouse_quality_followup.json"


def report(session, state, phase, **details):
    status = {"state": state, "phase": phase, "worker_pid": os.getpid(), "session": str(session),
              "updated_at": datetime.now().astimezone().isoformat(), **details}
    for attempt in range(12):
        try:
            write_json(session / "STATUS.json", status)
            return
        except PermissionError:
            if attempt == 11:
                raise
            time.sleep(.08 * (attempt + 1))


def run(session, source, *, settings=None, excluded_sources=(), excluded_splits=None, coverage=None, resume=False):
    settings = read(CONFIG) if settings is None else settings
    write_json(session / ("recovery_settings.json" if resume else "followup_settings.json"), settings)
    setup = read(source / "setup.json")
    old = read(source / MANIFEST)
    positions = [camera_position(row) for previous in (source, *excluded_sources)
                 for row in read(previous / MANIFEST)["frames"] if row["case"] == "capture0"
                 and (excluded_splits is None or row["split"] in excluded_splits)]
    oracle = session / ORACLE
    oracle.parent.mkdir(exist_ok=True)
    if resume:
        if read(oracle) != read(source / ORACLE):
            raise ValueError("The retained multiview capture uses different evaluation conditions")
    else:
        shutil.copy2(source / ORACLE, oracle)
    frames, navigation, outcomes = [], [], []
    counts = Counter()
    if resume:
        frames = read(session / MANIFEST)["frames"]
        navigation = read(session / "navigation.json")
        outcomes = read(session / "route_outcomes.json")
        initial_views = [row for row in frames if row["case"] == "capture0"]
        counts.update(row["split"] for row in initial_views)
        if (counts != read(session / "episode_result.json")["views"]
                or len(navigation) != len(initial_views) or len(frames) != 5 * len(initial_views)
                or not all(row["accepted_for_survey"] and row["status"] == "succeeded" for row in navigation)):
            raise ValueError("The retained multiview capture does not match its evidence records")
        positions.extend(camera_position(row) for row in initial_views)
    minimum = settings["minimum_views"]
    for route in (*settings["routes"], *settings["reserve_routes"]):
        name = route["name"]
        child = session / "routes" / name
        requested = route.get("minimum_views", {split: max(0, required - counts[split])
                                                 for split, required in minimum.items()})
        if resume:
            requested = {split: min(count, max(0, minimum[split] - counts[split]))
                         for split, count in requested.items()}
        if not any(requested.values()):
            continue
        child.parent.mkdir(exist_ok=True)
        report(session, "running", "collecting registered RGB-D at new Nav2 viewpoints",
               route=f"routes/{name}", accepted_views=dict(counts), planned_views=minimum,
               **({"coverage": coverage(frames)} if coverage else {}))
        try:
            launch_supplement(child, setup, route, requested, positions)
        except RuntimeError as error:
            outcomes.append({"route": name, "state": "failed", "detail": str(error)})
            write_json(session / "route_outcomes.json", outcomes)
            continue
        observations = supplemental_observations(child, session, positions)
        if observations is None:
            outcomes.append({"route": name, "state": "unusable"})
            write_json(session / "route_outcomes.json", outcomes)
            continue
        _, rows, arrivals, points = observations
        offset = len(navigation)
        remap = {entry["view"]: offset + i for i, entry in enumerate(arrivals)}
        for row in rows:
            index = remap[row["view"]]
            name_after = f'{row["zone"]}_{index:03}_{row["case"]}'
            destination = session / "sensor/frames" / name_after
            destination.mkdir(parents=True)
            for filename in ("rgb.png", "depth.npy"):
                os.link(child / "sensor/frames" / row["id"] / filename, destination / filename)
            frames.append({**row, "id": name_after, "view": index, "source": f'routes/{name}/{row["source"]}'})
        navigation.extend({**row, "view": remap[row["view"]], "route": name} for row in arrivals)
        positions.extend(points)
        added = Counter(row["split"] for row in arrivals)
        counts.update(added)
        outcomes.append({"route": name, "state": read(child / "episode_result.json")["state"], "accepted": dict(added)})
        write_json(session / "navigation.json", navigation)
        write_json(session / MANIFEST, {**old, "frames": frames})
        write_json(session / "route_outcomes.json", outcomes)

    missing = {split: required - counts[split] for split, required in minimum.items() if counts[split] < required}
    metrics = coverage(frames) if coverage else {}
    state = "failed" if missing else ("review_required" if metrics and not metrics["meets_diversity_target"] else "passed")
    write_json(session / "episode_result.json", {"state": state, "views": dict(counts), "frames": len(frames),
                                               "missing_views": missing, "routes": outcomes, "coverage": metrics})
    report(session, state, "new RGB-D collection finished", accepted_views=dict(counts), missing_views=missing,
           **({"coverage": metrics} if metrics else {}))
    return 1 if missing else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    args = parser.parse_args()
    session = args.session.resolve()
    source = session.parent / read(session / "LAUNCH.json")["source_run"]
    try:
        raise SystemExit(run(session, source))
    except Exception as error:
        (session / "capture_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        report(session, "failed", "new RGB-D collection stopped", detail=str(error))
        raise
