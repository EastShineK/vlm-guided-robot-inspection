"""Collect diverse robot camera positions while holding out new evaluation viewpoints."""

import argparse
from collections import Counter
from functools import partial
from math import atan2, degrees, hypot
from pathlib import Path
import re
import shutil
import traceback

from collect_quality_followup import report, run
from complete_driven_survey import MANIFEST, camera_position
from process_job import ROOT, read


CONFIG = ROOT / "configs/twin_update/warehouse_multiview_survey.json"
RECOVERY = ROOT / "configs/twin_update/warehouse_multiview_recovery.json"
SPLITS = ("train", "validation", "test")
DIRECTIONS = ("east", "northeast", "north", "northwest", "west", "southwest", "south", "southeast")
ORDER = ("train", "test", "train", "validation", "train", "train", "test", "train")


def route_settings(route, focus, *, train_only=False):
    coordinates = [(x, y) for y, row in route["rows"] for x in row]
    slots = ("train",) if train_only else ORDER
    counts = Counter(slots[index % len(slots)] for index in range(len(coordinates)))
    minimum = route.get("minimum_views")
    if minimum and any(counts[split] < minimum[split] for split in SPLITS):
        raise ValueError(f"Route {route['name']} is too short for its camera quotas: {counts}")
    visits = [{"split": slots[index % len(slots)],
               "goals": [[x, y, atan2(focus[1] - y, focus[0] - x)]]}
              for index, (x, y) in enumerate(coordinates)]
    return {**{key: value for key, value in route.items() if key != "rows"}, "navigation_timeout_sec": 70,
            "visits": visits}


def coverage(frames, focus, settings):
    splits = {}
    for split in SPLITS:
        headings, ranges = Counter(), Counter()
        for row in frames:
            if row["case"] != "capture0" or row["split"] != split:
                continue
            x, y, _ = camera_position(row)
            delta_x, delta_y = x - focus[0], y - focus[1]
            angle = degrees(atan2(delta_y, delta_x))
            distance = hypot(delta_x, delta_y)
            headings[DIRECTIONS[int((angle + 22.5) % 360 // 45)]] += 1
            ranges["near" if distance < 1.5 else "medium" if distance < 2.5 else "far"] += 1
        splits[split] = {"directions": dict(headings), "distance_bands": dict(ranges)}
    training = splits["train"]
    diverse = (sum(count >= settings["minimum_views_per_direction"] for count in training["directions"].values())
               >= settings["minimum_direction_sectors"]
               and all(training["distance_bands"].get(name, 0) >= settings["minimum_views_per_distance_band"]
                       for name in ("near", "medium", "far")))
    return {"splits": splits, "meets_diversity_target": diverse}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    session = args.session.resolve()
    if (session.parent != ROOT / "local_runs/twin_update" or not re.fullmatch(r"run_\d{8}_\d{6}_\d{3}", session.name)
            or read(session / "LAUNCH.json").get("action") != "CaptureMultiviewSurvey"):
        parser.error("Expected a new warehouse multiview run")
    try:
        settings = read(args.config)
        runs = settings["source_runs"]
        if not runs or any(not re.fullmatch(r"run_\d{8}_\d{6}_\d{3}(?:/confirmation)?", run) for run in runs):
            raise ValueError("Set source_runs in a local multiview config to the preceding capture run IDs")
        source, *earlier = (session.parent / item for item in runs)
        focus = read(source / "setup.json")["fixture"]["added_center_xy"]
        if args.resume:
            previous_status = read(session / "episode_result.json")
            if set(previous_status["missing_views"]) != {"train"}:
                raise ValueError("Multiview recovery requires an incomplete training split and complete holdouts")
            checkpoint = session / "initial_capture"
            checkpoint.mkdir(exist_ok=True)
            for file in (Path("STATUS.json"), Path("episode_result.json"), Path("navigation.json"),
                         Path("route_outcomes.json"), MANIFEST):
                backup = checkpoint / file
                if not backup.exists():
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(session / file, backup)
            settings.update(read(RECOVERY))
            for route in (*settings["routes"], *settings["reserve_routes"]):
                original = route["name"]
                counter = 1
                while (session / "routes" / route["name"]).exists():
                    route["name"] = f"{original}_{counter}"
                    counter += 1
        settings = {**settings,
                    "routes": [route_settings(route, focus, train_only=args.resume) for route in settings["routes"]],
                    "reserve_routes": [route_settings(route, focus, train_only=args.resume) for route in settings["reserve_routes"]]}
        return run(session, source, settings=settings, excluded_sources=earlier, excluded_splits={"test"},
                   coverage=partial(coverage, focus=focus, settings=settings), resume=args.resume)
    except Exception as error:
        (session / "capture_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        report(session, "failed", "multiview RGB-D collection stopped", detail=str(error))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
