"""Score complete paired trials using evaluation-only USD answers."""

import argparse
from collections import Counter
import csv
import json
from math import dist
from pathlib import Path
import random
from statistics import mean

from server.inspection_evaluation.protocol import METHODS
from server.target_verification.protocol import write_json


def jsonl(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines() if row.strip()]


def position_error(point, obj):
    a, b = obj["bbox_world_m"]
    return sum(max(lo - x, 0, x - hi) ** 2 for lo, x, hi in zip(a, point, b)) ** .5


def score(row, answer, shortest):
    def matches(item):
        return any(item["label"] == target["label"] and position_error(item["center_world_m"], target) <= .18
                   for target in answer["targets"])

    candidates = row.get("candidates", [])
    selected = row.get("selected")
    correct = bool(selected and matches(selected))
    navigation = row.get("navigation", [])
    decisions = row.get("verification", [])
    terminal = row["terminal"]
    claimed = terminal in ("verified", "oracle_arrived")
    contact = row.get("contact_reports")
    succeeded = bool(claimed and correct and contact == 0)
    path_length = sum(item["feedback_path_length_m"] for item in navigation)
    camera = row.get("final_camera_world")
    activation = next((nav for nav in navigation if nav["obstacle_activation"]), None)
    reobservation_nav = row.get("reobservation_navigation")
    taxonomy = terminal
    if claimed:
        taxonomy = "success" if succeeded else "verification_false_positive" if not correct else "collision"
    elif selected and not correct:
        taxonomy = "wrong_cluster"
    elif terminal in ("rejected", "uncertain") and correct:
        taxonomy = "verification_false_negative"
    return {
        "id": row["id"], "method": row["method"], "split": row["split"], "category": row["category"],
        "terminal": terminal, "failure": taxonomy, "top1": bool(candidates and matches(candidates[0])),
        "top3": any(matches(item) for item in candidates[:3]), "correct_candidate": correct, "claimed": claimed,
        "center_error_m": min((dist(selected["center_world_m"], obj["center_world_m"])
                               for obj in answer["targets"]), default=None) if selected else None,
        "success": succeeded, "navigation_success": bool(navigation and navigation[0]["status"] == "succeeded"),
        "path_length_m": path_length,
        "spl": float(succeeded) * shortest / max(shortest, path_length, 1e-9) if shortest is not None else None,
        "distance_to_target_m": min(position_error(camera, obj) for obj in answer["targets"]) if camera else None,
        "navigation_seconds": sum(nav["wall_time_sec"] for nav in navigation),
        "contact_reports": contact, "recoveries": sum(nav["recoveries"] or 0 for nav in navigation),
        "obstacle_triggered": activation is not None,
        "dynamic_plan_avoided_fixture": bool(activation and activation["obstacle_activation"].get("published_avoiding_plan")),
        "plan_publications_after_obstacle": activation["plans_after_obstacle"] if activation else None,
        "wall_time_sec": row.get("wall_time_sec"), "reobserved": row.get("reobserve", False),
        "reobservation_path_m": reobservation_nav["feedback_path_length_m"] if reobservation_nav else sum(
            nav["feedback_path_length_m"] for nav in navigation[1:]),
        "reobservation_navigation_success": bool(reobservation_nav and reobservation_nav["status"] == "succeeded"),
        "initial_uncertain": bool(decisions and decisions[0]["decision"] == "uncertain"),
        "valid_verdicts": sum(bool(d["verdict"]) for d in decisions), "verdict_attempts": len(decisions),
        "visual_vlm_sec": [d["latency_sec"] for d in decisions],
        "parser_sec": row.get("parser_latency_sec"), "memory_sec": row.get("query_latency_sec"),
        "detector_sec": row.get("detector_latency_sec"), "render_sec": row.get("render_seconds", []),
    }


def percentile(values, fraction):
    sequence = sorted(values)
    if not sequence:
        return None
    position = (len(sequence) - 1) * fraction
    index = int(position)
    return sequence[index] + (sequence[min(index + 1, len(sequence) - 1)] - sequence[index]) * (position - index)


def summarize(rows):
    def ratio(n, d):
        return n / d if d else None

    def m(field):
        samples = [r[field] for r in rows if r[field] is not None]
        return mean(samples) if samples else None

    oracle = rows[0]["method"] == "usd_oracle"
    positives = sum(r["correct_candidate"] for r in rows)
    calls = sum(r["claimed"] for r in rows)
    tp = sum(r["claimed"] and r["correct_candidate"] for r in rows)
    uncertain = sum(r["initial_uncertain"] for r in rows)
    latencies = [value for r in rows for value in r["visual_vlm_sec"]]
    return {
        "episodes": len(rows), "top1": m("top1"), "top3": m("top3"), "task_success": m("success"),
        "navigation_success": m("navigation_success"), "spl_with_oracle_route": m("spl"),
        "spl_coverage": sum(r["spl"] is not None for r in rows),
        "verification_precision": None if oracle else ratio(tp, calls),
        "verification_recall_given_correct_candidate": None if oracle else ratio(tp, positives),
        "verification_f1": None if oracle else ratio(2 * tp, calls + positives),
        "false_verification_rate": None if oracle else ratio(calls - tp, len(rows) - positives),
        "semantic_wrong_top1_rate": mean(bool(r["center_error_m"] is not None and not r["top1"]) for r in rows),
        "schema_valid_rate": ratio(sum(r["valid_verdicts"] for r in rows), sum(r["verdict_attempts"] for r in rows)),
        "uncertain_rate": ratio(uncertain, sum(r["verdict_attempts"] > 0 for r in rows)),
        "uncertain_to_success": ratio(sum(r["initial_uncertain"] and r["success"] for r in rows), uncertain),
        "reobservation_rate": m("reobserved"), "mean_additional_path_m": m("reobservation_path_m"),
        "reobservation_navigation_successes": sum(r["reobservation_navigation_success"] for r in rows),
        "reobservation_verification_trials": sum(r["reobservation_navigation_success"] and r["verdict_attempts"] >= 2
                                                 for r in rows),
        "verification_trials": sum(r["verdict_attempts"] > 0 for r in rows),
        "gaussian_render_trials": sum(bool(r["render_sec"]) for r in rows),
        "mean_path_m": m("path_length_m"), "mean_distance_to_target_m": m("distance_to_target_m"),
        "mean_center_error_m": m("center_error_m"), "mean_navigation_sec": m("navigation_seconds"),
        "mean_end_to_end_sec": m("wall_time_sec"),
        "median_end_to_end_sec": percentile([r["wall_time_sec"] for r in rows if r["wall_time_sec"] is not None], .5),
        "contacts": sum(r["contact_reports"] or 0 for r in rows),
        "contact_coverage": sum(r["contact_reports"] is not None for r in rows),
        "recoveries": sum(r["recoveries"] for r in rows),
        "dynamic_obstacle_trials": sum(r["obstacle_triggered"] for r in rows),
        "dynamic_avoiding_plan_trials": sum(r["dynamic_plan_avoided_fixture"] for r in rows),
        "plan_publications_after_obstacle": sum(r["plan_publications_after_obstacle"] or 0 for r in rows),
        "median_visual_vlm_sec": percentile(latencies, .5), "p95_visual_vlm_sec": percentile(latencies, .95),
        "mean_parser_sec": m("parser_sec"), "mean_detector_sec": m("detector_sec"), "mean_memory_query_sec": m("memory_sec"),
        "median_gaussian_render_call_sec": percentile([t for r in rows for t in r["render_sec"]], .5),
        "failure_counts": dict(Counter(r["failure"] for r in rows if r["failure"] != "success")),
    }


def pairs(a, b):
    by_id_a = {row["id"]: row["success"] for row in a}
    by_id_b = {row["id"]: row["success"] for row in b}
    if by_id_a.keys() != by_id_b.keys():
        raise ValueError("Paired comparison requires the same experiment IDs")
    deltas = [int(by_id_b[key]) - int(by_id_a[key]) for key in sorted(by_id_a)]
    rng = random.Random(715)
    samples = [mean(rng.choices(deltas, k=len(deltas))) for _ in range(5000)]
    return {"n": len(deltas), "absolute_difference": mean(deltas),
            "bootstrap_95_ci": [percentile(samples, .025), percentile(samples, .975)],
            "b_only": deltas.count(1), "a_only": deltas.count(-1)}


def plot(output, metrics):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return "matplotlib unavailable"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, name, label in zip(axes, ("task_success", "mean_end_to_end_sec"), ("Task success", "End-to-end seconds")):
        ax.barh(list(metrics), [value[name] or 0 for value in metrics.values()], color="#007d86")
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=.25)
        if name == "task_success":
            ax.set_xlim(0, 1)
    fig.savefig(output / "baseline_comparison.png", dpi=150)
    plt.close(fig)
    return "baseline_comparison.png"


def aggregate(run, output):
    frozen = run / "frozen"
    tasks = {row["id"]: row for row in jsonl(frozen / "public_tasks.jsonl")}
    oracle = {row["id"]: row for row in jsonl(frozen / "oracle_ground_truth.jsonl")}
    rows_by_split = {}
    output.mkdir(parents=True, exist_ok=True)
    for split in ("development", "final"):
        split_tasks = [row for row in tasks.values() if row["split"] == split]
        by_method = {method: [] for method in METHODS}
        ready = all((run / "episodes" / task["id"] / method / "summary.json").is_file()
                    for task in split_tasks for method in METHODS)
        if not ready:
            continue
        for task in split_tasks:
            directory = run / "episodes" / task["id"]
            upper = json.loads((directory / "usd_oracle/summary.json").read_text(encoding="utf-8"))
            for method in METHODS:
                row = json.loads((directory / method / "summary.json").read_text(encoding="utf-8"))
                if (row["id"], row["method"]) != (task["id"], method):
                    raise ValueError("Trial identity mismatch")
                by_method[method].append(score(row, oracle[task["id"]], upper.get("shortest_checked_m")))
        rows = [row for trials in by_method.values() for row in trials]
        write_json(output / f"{split}_episodes.json", rows)
        with (output / f"{split}_episodes.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        metrics = {method: summarize(trials) for method, trials in by_method.items()}
        comparisons = {
            f"{a}_vs_{b}": pairs(by_method[a], by_method[b]) for a, b in
            [("object_map", "semantic_gs"), ("object_map", "gaussian_single"),
             ("gaussian_single", "semantic_gs"), ("keyframe_reobserve", "semantic_gs")]
        }
        rows_by_split[split] = {"methods": metrics, "paired_success": comparisons}
        if split == "final":
            rows_by_split[split]["plot"] = plot(output, metrics)
            cases = {}
            for method, trials in by_method.items():
                cases[method] = {"success_examples": [r["id"] for r in trials if r["success"]][:2],
                                 "failure_examples": [r["id"] for r in trials if not r["success"]][:2]}
            cases["gaussian_only_success"] = [a["id"] for a, b in zip(by_method["semantic_gs"], by_method["keyframe_reobserve"])
                                             if a["success"] and not b["success"]]
            cases["keyframe_only_success"] = [a["id"] for a, b in zip(by_method["keyframe_reobserve"], by_method["semantic_gs"])
                                             if a["success"] and not b["success"]]
            write_json(output / "case_index.json", cases)
            gain = comparisons["keyframe_reobserve_vs_semantic_gs"]
            rows_by_split[split]["inspection_3dgs_conclusion"] = (
                "The matched keyframe comparison supports using 3DGS for inspection."
                if gain["bootstrap_95_ci"][0] > 0 else
                "This evaluation does not establish an inspection success gain over the matched keyframe baseline."
            )
    write_json(output / "report.json", rows_by_split)
    return rows_by_split


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    options = cli.parse_args()
    aggregate(options.run, options.output)
