"""Verify obstacle-replanning trials using ROS observations, contacts, bags and viewport frames."""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3
from statistics import median
import subprocess

import numpy as np
from PIL import Image
import yaml

from evidence import crossing_offset


FLOORS = {
    "/World/warehouse_with_forklifts/GroundPlane/collisionPlane",
    "/World/warehouse_with_forklifts/Warehouse_Empty_small_realtime/GroundPlane/CollisionPlane",
}
GLOBAL = "/global_costmap/costmap"
LOCAL = "/local_costmap/costmap"
BAG_REQUIRED = {
    "/clock", "/tf", "/chassis/odom", "/cmd_vel", "/plan", "/local_plan", "/scan",
    GLOBAL, LOCAL,
}
SCENARIOS = ("baseline", "static", "dynamic")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def static_map_check(descriptor, box):
    meta = yaml.safe_load(descriptor.read_text(encoding="utf-8"))
    image = descriptor.parent / meta["image"]
    with Image.open(image) as source:
        pixels = np.flipud(np.asarray(source.convert("L"), dtype=float)) / 255.0
    occupancy = pixels if bool(meta["negate"]) else 1.0 - pixels
    ox, oy, angle = meta["origin"]
    res = meta["resolution"]
    rows, cols = np.ogrid[:pixels.shape[0], :pixels.shape[1]]
    dx, dy = (cols + 0.5)*res, (rows + 0.5)*res
    c, s = math.cos(angle), math.sin(angle)
    mx, my = ox + c*dx - s*dy, oy + s*dx + c*dy
    mask = ((np.abs(mx - box["map_xy"][0]) <= box["size_xyz"][0]/2) &
            (np.abs(my - box["map_xy"][1]) <= box["size_xyz"][1]/2))
    total = int(mask.sum())
    free = int(np.count_nonzero(mask & (occupancy < meta["free_thresh"])))
    return dict(all_free=free == total and total > 0, cells=total, free_cells=free,
                yaml=descriptor.name, image=image.name, resolution_m=res, origin=meta["origin"],
                image_sha256=hashlib.sha256(image.read_bytes()).hexdigest())


def contact_result(contacts):
    ground = sum(contacts.get(path, 0) for path in FLOORS)
    other = {path: count for path, count in contacts.items() if path not in FLOORS and count > 0}
    return ground, other, True if other else (False if ground > 0 else None)


def bag_result(directory, subscribed_counts):
    files = list(directory.glob("*.db3"))
    counts = Counter()
    first = last = None
    for path in files:
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError(f"Corrupt rosbag: {path}")
            counts.update(dict(db.execute(
                "SELECT topics.name, COUNT(messages.id) FROM topics "
                "LEFT JOIN messages ON topics.id=messages.topic_id GROUP BY topics.id"
            )))
            begin, end = db.execute("SELECT min(timestamp), max(timestamp) FROM messages").fetchone()
            if begin is not None:
                first = begin if first is None else min(first, begin)
                last = end if last is None else max(last, end)
    missing = sorted(t for t in BAG_REQUIRED if counts[t] == 0)
    return dict(verified=bool(files) and not missing and dict(counts) == subscribed_counts
                and (directory / "metadata.yaml").is_file(), first_ns=first, last_ns=last,
                messages=sum(counts.values()), missing=missing, topics=dict(counts))


def video_result(directory, expected_count):
    frames = read_json(directory / "frame_times.json")
    if len(frames) < 2 or len(frames) != expected_count:
        raise ValueError(f"Incomplete viewport capture in {directory}")
    stamps = [f["wall_ns"] for f in frames]
    lines = ["ffconcat version 1.0"]
    for i, frame in enumerate(frames):
        name = frame["file"]
        if name != f"{i:06d}.png" or not (directory / "frames" / name).is_file():
            raise ValueError(f"Missing viewport frame {name} in {directory}")
        lines.append(f"file 'frames/{name}'")
        if i + 1 < len(frames):
            delta = (stamps[i + 1] - stamps[i]) / 1e9
            if delta <= 0:
                raise ValueError("Non-monotonic viewport timestamps")
            lines.append(f"duration {delta:.6f}")
    manifest = directory / "frames.ffconcat"
    manifest.write_text("\n".join(lines) + "\n", encoding="ascii")
    output = directory / "viewport.mp4"
    # Each trial directory is exclusive. Reuse its encoded video on repeated analysis.
    if not output.exists() or (directory / "frame_times.json").stat().st_mtime > output.stat().st_mtime:
        temporary = directory / "viewport.encoding.mp4"
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "concat",
                        "-safe", "0", "-i", str(manifest), "-vf", "fps=10,format=yuv420p",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                        "-movflags", "+faststart", str(temporary)], check=True)
        temporary.replace(output)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height,codec_name,nb_frames,duration", "-of", "json",
                            str(output)], capture_output=True, check=True, text=True)
    stream = json.loads(probe.stdout)["streams"][0]
    elapsed = (stamps[-1] - stamps[0]) / 1e9
    verified = (stream["codec_name"] == "h264" and int(stream["nb_frames"]) >= 2
                and abs(float(stream["duration"]) - elapsed) <= 0.35)
    return dict(verified=verified, file=output.name, source_frames=len(frames),
                first_ns=stamps[0], last_ns=stamps[-1], **stream)


def analyze_trial(directory, config, baseline):
    trial = read_json(directory / "trial.json")
    events = {event["kind"]: event for event in trial["events"]}
    action = trial["action"]
    with (directory / "observations.jsonl").open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    start, end = (events[k]["wall_ns"] for k in ("goal_sent", "goal_finished"))
    spawn = events.get("spawn", {}).get("stage", {}).get("wall_ns")
    scenario = directory.name.split("_")[0]
    path = [r for r in rows if r["topic"] == "/plan" and start <= r["wall_ns"] <= end
            and r["crossing_m"] is not None]
    moving = [r for r in rows if r["topic"] == "/chassis/odom" and start <= r["wall_ns"] <= end]
    before = [r["crossing_m"] for r in path if spawn is None or r["wall_ns"] < spawn]
    after = [r for r in path if spawn is not None and r["wall_ns"] >= spawn]
    first_plan = path[0]["crossing_m"] if path else None
    after_rows = [r for r in rows if spawn is not None and spawn <= r["wall_ns"] <= end
                  and r["phase"] == "box_present"]
    scan = [r for r in after_rows if r["topic"] == "/scan" and r["hits"] >= 2]
    ref = trial["clear_reference"]
    first_seen_ns = scan[0]["wall_ns"] if scan else None
    grids = {}
    for topic in (LOCAL, GLOBAL):
        grid = [r for r in after_rows if r["topic"] == topic]
        new = [r for r in grid if r["lethal"] > ref[topic]["lethal"]
               and r["inflated"] > ref[topic]["inflated"]]
        grids[topic] = dict(lethal_peak=max((r["lethal"] for r in grid), default=0),
                            inflated_peak=max((r["inflated"] for r in grid), default=0),
                            first_update_ns=new[0]["wall_ns"] if new else None)
    executed = crossing_offset([r["map_xy"] for r in moving], config["start"], config["goal"],
                               config["box"]["map_xy"])
    length = sum(math.dist(a["odom_xy"], b["odom_xy"]) for a, b in zip(moving, moving[1:]))
    reference = before[-1] if scenario == "dynamic" and before else baseline.get("plan_m")
    half_width = config["box"]["size_xyz"][1] / 2
    def detour(offset, prior):
        return (offset is not None and prior is not None and abs(prior) <= half_width + 0.1
                and abs(offset) >= half_width + 0.07 and abs(offset - prior) >= 0.35)
    redirected = [r for r in after if detour(r["crossing_m"], reference)
                  and first_seen_ns is not None and r["wall_ns"] >= first_seen_ns]
    route_entered = events.get("route_entered", {})
    if scenario == "static":
        indices = [e["kind"] for e in trial["events"]]
        ordering = ("pre_goal_detection" in events and
                    indices.index("spawn") < indices.index("pre_goal_detection") < indices.index("goal_sent")
                    and first_seen_ns is not None and first_seen_ns <= start
                    and all(g["first_update_ns"] is not None and g["first_update_ns"] <= start for g in grids.values()))
    elif scenario == "dynamic":
        ordering = (spawn is not None and start < route_entered.get("wall_ns", 0) <= spawn
                    and route_entered.get("travel_m", 0) >= config["dynamic_trigger_travel_m"] and bool(before))
    else:
        ordering = spawn is None
    floor, other, collision = contact_result(trial["physics_video"]["contacts"])
    bag = bag_result(directory / "bag", trial["topic_counts"])
    video = video_result(directory, trial["physics_video"]["frame_count"])
    overlap = (bag["first_ns"] is not None and bag["first_ns"] <= start and bag["last_ns"] >= end
               and video["first_ns"] <= start + 1_000_000_000 and video["last_ns"] >= end - 500_000_000)
    return dict(trial=directory.name, scenario=scenario, goal=action["status"], reason=action.get("failure_reason"),
                odom_length_m=length, navigation_sec=action["navigation_sec"], wall_sec=action["wall_sec"],
                recoveries=action["recoveries"], start_pose=trial["start_pose"], final_pose=trial["final_pose"],
                clear=(ref["/scan"]["hits"] == ref[GLOBAL]["lethal"] == ref[LOCAL]["lethal"] == 0),
                lidar_detected=len(scan) >= 2, scan_messages=len(scan),
                first_detection_wall_sec=(first_seen_ns - spawn) / 1e9 if scan else None,
                max_scan_hits=max((r["hits"] for r in scan), default=0), costmaps=grids,
                first_plan_m=first_plan, pre_spawn_plan_m=before[-1] if before else None,
                post_plan_m=redirected[0]["crossing_m"] if redirected else None,
                initial_detour=scenario == "static" and detour(first_plan, reference),
                global_path_changed=bool(redirected), executed_crossing_m=executed,
                executed_detour=detour(executed, baseline.get("executed_m")), order_verified=ordering,
                route_entry_travel_m=route_entered.get("travel_m"),
                collider=events.get("spawn", {}).get("stage", {}).get("collider"),
                collision=collision, non_floor_contacts=other, floor_contacts=floor,
                bag=bag, video=video, simultaneous=overlap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--map-yaml", type=Path, help="Warehouse map descriptor passed to Nav2")
    options = parser.parse_args()
    suite = options.suite.resolve()
    config = read_json(suite / "config.json")
    descriptor = options.map_yaml
    if descriptor is None:
        from ament_index_python.packages import get_package_share_directory
        descriptor = Path(get_package_share_directory("carter_navigation")) / "maps/carter_warehouse_navigation.yaml"
    static_map = static_map_check(descriptor, config["box"])
    trials = []
    baseline = {}
    for scenario in SCENARIOS:
        for index in range(1, 4):
            trial = suite / f"{scenario}_{index:02d}"
            print(f"Verifying {trial.name}", flush=True)
            trials.append(analyze_trial(trial, config, baseline))
        if scenario == "baseline":
            baseline = {key: median(row[field] for row in trials) for key, field in (
                ("plan_m", "first_plan_m"), ("executed_m", "executed_crossing_m"),
                ("length_m", "odom_length_m"), ("navigation_sec", "navigation_sec"))}
    for row in trials:
        row["extra_path_length_m"] = row["odom_length_m"] - baseline["length_m"]
        row["extra_time_sec"] = (row["navigation_sec"] - baseline["navigation_sec"]
                                 if row["navigation_sec"] is not None else None)
    boxes = [r for r in trials if r["scenario"] != "baseline"]
    checks = {
        "original_map_free": static_map["all_free"],
        "baseline": all(r["goal"] == "succeeded" and r["clear"] and r["collision"] is False
                        for r in trials[:3]),
        "sensor_6_of_6": all(r["lidar_detected"] and r["clear"] for r in boxes),
        "costmap_6_of_6": all(all(g["first_update_ns"] is not None for g in r["costmaps"].values())
                              for r in boxes),
        "collision_0_of_6": all(r["collision"] is False and r["collider"] is True for r in boxes),
        "goals_at_least_5_of_6": sum(r["goal"] == "succeeded" for r in boxes) >= 5,
        "failure_reason_recorded": all(r["goal"] == "succeeded" or r["reason"] for r in boxes),
        "timing_and_detour": all(r["order_verified"] and (r["global_path_changed"] or r["executed_detour"])
                                 and (r["scenario"] != "static" or r["initial_detour"]) for r in boxes),
        "recordings": all(r["simultaneous"] and r["bag"]["verified"] and r["video"]["verified"]
                          for r in trials),
    }
    summary = dict(passed=all(checks.values()), checks=checks, original_map=static_map,
                   baseline_medians=baseline, trials=trials)
    (suite / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    fields = ("trial", "goal", "collision", "lidar_detected", "global_path_changed", "executed_detour",
              "first_plan_m", "executed_crossing_m", "odom_length_m", "navigation_sec", "recoveries",
              "extra_path_length_m", "extra_time_sec", "first_detection_wall_sec")
    with (suite / "results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trials)
    print(json.dumps(checks, indent=2))
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
