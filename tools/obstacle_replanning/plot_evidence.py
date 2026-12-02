"""Plot the nine recorded trajectories and one moving-obstacle trial's actual global costmaps."""

import argparse
import json
import math
from pathlib import Path
import sqlite3

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from nav_msgs.msg import OccupancyGrid
from rclpy.serialization import deserialize_message

from evidence import grid_counts


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def samples(directory):
    with (directory / "observations.jsonl").open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def crop_grid(msg, center, size):
    info = msg.info
    q = info.origin.orientation
    angle = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
    if abs(angle) > 1e-6 or msg.header.frame_id != "map":
        raise ValueError("The warehouse plot expects an axis-aligned global costmap in map")
    ox, oy = info.origin.position.x, info.origin.position.y
    data = np.frombuffer(msg.data, dtype=np.int8).reshape(info.height, info.width)
    counts = grid_counts(data, info.resolution, (ox, oy, angle), center, size)
    step = info.resolution
    x, y = center
    ix0, ix1 = max(0, math.floor((x - 2.4 - ox)/step)), min(info.width, math.ceil((x + 2.4 - ox)/step))
    iy0, iy1 = max(0, math.floor((y - 1.8 - oy)/step)), min(info.height, math.ceil((y + 1.8 - oy)/step))
    extent = (ox + ix0*step, ox + ix1*step, oy + iy0*step, oy + iy1*step)
    return data[iy0:iy1, ix0:ix1].copy(), extent, counts


def costmaps(directory, center, size, spawn, finished):
    before = after = None
    for path in sorted((directory / "bag").glob("*.db3")):
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            sql = ("SELECT timestamp, data FROM messages JOIN topics ON messages.topic_id=topics.id "
                   "WHERE topics.name='/global_costmap/costmap' AND timestamp<=? ORDER BY timestamp")
            for stamp, raw in db.execute(sql, (finished,)):
                data, extent, counts = crop_grid(deserialize_message(raw, OccupancyGrid), center, size)
                if stamp < spawn and counts["lethal"] == 0:
                    before = (data, extent, counts)
                elif stamp >= spawn and counts["lethal"] > 0 and (after is None or counts["lethal"] > after[2]["lethal"]):
                    after = (data, extent, counts)
    if before is None or after is None:
        raise ValueError("The bag lacks a clear reference or an occupied global costmap")
    return before, after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--trial", choices=["dynamic_01", "dynamic_02", "dynamic_03"], default="dynamic_01")
    args = parser.parse_args()
    suite = args.suite.resolve()
    config = load(suite / "config.json")
    summary = load(suite / "summary.json")
    cx, cy = config["box"]["map_xy"]
    w, h, _ = config["box"]["size_xyz"]
    fig = plt.figure(figsize=(12, 7), layout="constrained")
    top, left, right = fig.subplot_mosaic([["routes", "routes"], ["before", "after"]]).values()
    labels = {"baseline": "No obstacle", "static": "Box before departure", "dynamic": "Box during motion"}
    colors = {"baseline": "#576574", "static": "#167761", "dynamic": "#c1531b"}
    for row in summary["trials"]:
        directory = suite / row["trial"]
        events = {e["kind"]: e["wall_ns"] for e in load(directory / "trial.json")["events"]}
        xy = np.array([r["map_xy"] for r in samples(directory) if r["topic"] == "/chassis/odom"
                       and events["goal_sent"] <= r["wall_ns"] <= events["goal_finished"]])
        label = labels[row["scenario"]] if row["trial"].endswith("01") else None
        if len(xy):
            top.plot(*xy.T, color=colors[row["scenario"]], label=label, alpha=0.82, linewidth=1.6)
    for axes in (top, left, right):
        axes.set_aspect("equal")
        axes.set_xlabel("Map x (m)")
        axes.set_ylabel("Map y (m)")
        axes.add_patch(Rectangle((cx-w/2, cy-h/2), w, h, facecolor="none", edgecolor="#282828",
                                 linestyle="--", linewidth=1.4, zorder=5))
    top.scatter(*config["start"][:2], marker="o", color="#222222", s=45, label="Start")
    top.scatter(*config["goal"][:2], marker="*", color="#222222", s=90, label="Goal")
    top.set_title("Executed trajectories in the warehouse • three runs per condition", loc="left")
    top.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=5, frameon=False)
    top.grid(alpha=0.2)
    selected = suite / args.trial
    events = {e["kind"]: e for e in load(selected / "trial.json")["events"]}
    before, after = costmaps(selected, (cx, cy), (w, h), events["spawn"]["stage"]["wall_ns"],
                             events["goal_finished"]["wall_ns"])
    cmap = plt.get_cmap("magma_r").copy()
    cmap.set_bad("#9ca3af")
    for axes, grid, title in ((left, before, "Before spawn"), (right, after, "After detection")):
        data, extent, counts = grid
        im = axes.imshow(np.ma.masked_less(data, 0), origin="lower", extent=extent,
                         interpolation="nearest", cmap=cmap, vmin=0, vmax=100)
        axes.set_title(f"{title} • {counts['lethal']} lethal cells near box", loc="left")
    fig.colorbar(im, ax=[left, right], label="Global costmap (occupancy scale)", shrink=0.85)
    fig.suptitle(f"Nova Carter obstacle avoidance   |   costmaps from {args.trial}",
                 fontsize=15)
    fig.savefig(suite / "replanning_evidence.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
