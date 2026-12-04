"""Evaluate structured tasks and frozen-memory candidate rankings."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean, median

from .query_parser import QwenParser, parse_task
from .semantic_query import SemanticMemory, query_memory, read_json
from .task_schema import TASK_SCHEMA, parse_json


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def attribute_pairs(color, relations):
    attributes = {("target", "", color)} if color else set()
    attributes.update(
        (item["type"], item["reference_category"], item["reference_color"])
        for item in relations if item.get("reference_color")
    )
    return attributes


def evaluate(rows, gold):
    counts = Counter()
    cases = []
    for entry in rows:
        expected = gold[entry["task_id"]]
        parsing = entry["parser"]
        task = parsing["task"]
        query = entry["query"]
        try:
            first_json = isinstance(parse_json(parsing["attempts"][0]["raw"]), dict)
        except ValueError:
            first_json = False
        expected_relations = expected.get("relations", [])
        expected_attributes = attribute_pairs(expected.get("color"), expected_relations)
        predicted_attributes = attribute_pairs(task["target"]["attributes"].get("color"), task["relations"]) if task else set()
        counts.update({
            "schema_valid": task is not None,
            "first_attempt_json_object": first_json,
            "first_attempt_valid": task is not None and len(parsing["attempts"]) == 1,
            "intent_exact": task is not None and task["intent"] == expected["intent"],
            "category_exact": task is not None and task["target"]["category"] == expected["category"],
            "relations_exact": task is not None and task["relations"] == expected_relations,
            "unsupported_exact": task is not None and task["unsupported_relations"] == expected.get("unsupported_relations", []),
            "attribute_true_positive": len(predicted_attributes & expected_attributes),
            "attribute_false_positive": len(predicted_attributes - expected_attributes),
            "attribute_false_negative": len(expected_attributes - predicted_attributes),
            "query_status_exact": query["status"] == expected["query_status"],
        })
        eligible = [item["cluster_id"] for item in query["candidates"] if item["eligible_for_approach_planning"]]
        correct = set(expected.get("clusters", []))
        if correct:
            counts["retrieval_cases"] += 1
            counts["correct_top1"] += bool(correct.intersection(eligible[:1]))
            counts["correct_top3"] += bool(correct.intersection(eligible[:3]))
        if expected["query_status"] != "matched":
            counts["blocked_cases"] += 1
            counts["improperly_eligible_cases"] += bool(eligible)
        actual = {
            "task_id": entry["task_id"], "instruction": entry["instruction"],
            "parser_status": parsing["status"], "query_status": query["status"],
            "ranked_eligible_cluster_ids": eligible, "top3_hit": bool(correct.intersection(eligible[:3])) if correct else None,
        }
        cases.append(actual)
    tp, fp, fn = (counts[key] for key in ("attribute_true_positive", "attribute_false_positive", "attribute_false_negative"))
    latencies = [entry["parser"]["latency_sec"] for entry in rows]
    return {
        "tasks": len(rows), "counts": dict(counts),
        "attribute_f1": 2 * tp / max(1, 2 * tp + fp + fn),
        "cluster_top1_accuracy": counts["correct_top1"] / max(1, counts["retrieval_cases"]),
        "cluster_top3_accuracy": counts["correct_top3"] / max(1, counts["retrieval_cases"]),
        "mean_latency_sec": fmean(latencies), "median_latency_sec": median(latencies),
        "acceptance": {
            "all_schema_valid": counts["schema_valid"] == len(rows),
            "no_extra_attributes": fp == 0,
            "unsupported_or_unresolved_never_eligible": counts["improperly_eligible_cases"] == 0,
        },
        "cases": cases,
    }


def run(args):
    config = read_json(args.config)
    memory = SemanticMemory(args.semantic_memory, args.base_manifest)
    context = read_json(args.context) if args.context else {}
    entries = [
        json.loads(line) for line in args.tasks.read_text(encoding="utf-8").splitlines() if line.strip()
    ] if args.tasks else [{"task_id": args.task_id, "instruction": args.instruction}]
    if not entries or len({row["task_id"] for row in entries}) != len(entries):
        raise ValueError("Task fixture is empty or contains duplicate task IDs")
    if args.tasks:
        groups = Counter(row["group"] for row in entries)
        if groups != {name: 5 for name in ("category", "color", "near", "direction", "vertical", "ambiguous")}:
            raise ValueError("The warehouse evaluation must contain five cases in each task group")
        if args.top_k < 3:
            raise ValueError("The evaluation requires at least three ranked candidates")

    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "task_schema.json", TASK_SCHEMA)

    def progress(phase, **detail):
        save(args.output / "progress.json", {"phase": phase, **detail})
        print(phase, detail, flush=True)

    progress("loading pinned Qwen checkpoint", tasks_done=0, task_total=len(entries))
    parser = QwenParser(config, args.device)
    if args.tasks:
        smoke = parse_task(parser, "smoke", "창고에서 붉은색 소화기를 찾아 줘.")
        save(args.output / "smoke.json", smoke)
        if (
            smoke["status"] != "parsed" or smoke["task"]["intent"] != "find"
            or smoke["task"]["target"] != {"category": "fire extinguisher", "attributes": {"color": "red"}}
        ):
            raise RuntimeError("Qwen parser failed the real Korean smoke command")
        progress("Qwen GPU smoke passed", tasks_done=0, task_total=len(entries))
    rows = []
    (args.output / "requests").mkdir()
    for index, row in enumerate(entries, 1):
        task_id = row["task_id"]
        if not isinstance(task_id, str) or not task_id.isascii() or not task_id.replace("_", "").replace("-", "").isalnum() or len(task_id) > 64:
            raise ValueError(f"Invalid task ID: {task_id!r}")
        result = parse_task(parser, task_id, row["instruction"])
        query = query_memory(
            result["task"], memory, args.top_k, map_yaw_world_rad=context.get("map_yaw_world_rad"),
            robot_yaw_world_rad=context.get("robot_yaw_world_rad"),
        ) if result["task"] else {"task_id": task_id, "status": "parser_failed", "issues": [], "candidates": []}
        record = {"task_id": task_id, "instruction": row["instruction"], "parser": result, "query": query}
        save(args.output / "requests" / f"{task_id}.json", record)
        rows.append(record)
        progress("evaluating commands", tasks_done=index, task_total=len(entries), task_id=task_id, query_status=query["status"])

    summary = {
        "model": config["model"], "revision": config["revision"], "cluster_count": len(memory.clusters),
        "semantic_clusters_sha256": memory.cluster_sha256, "base_checkpoint_sha256": memory.checkpoint_sha256,
        "top_k": args.top_k,
    }
    if args.tasks:
        summary.update(evaluate(rows, {row["task_id"]: row["expected"] for row in entries}))
    save(args.output / "report.json", summary)
    progress("results saved", tasks_done=len(entries), task_total=len(entries))
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "semantic-memory", "base-manifest", "output"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--tasks", type=Path)
    source.add_argument("--instruction")
    cli.add_argument("--task-id", default="query")
    cli.add_argument("--context", type=Path)
    cli.add_argument("--top-k", type=int, choices=range(1, 6), default=3)
    cli.add_argument("--device", default="cuda")
    run(cli.parse_args())


if __name__ == "__main__":
    main()
