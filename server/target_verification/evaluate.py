"""Evaluate accepted verification decisions on manually annotated warehouse fixtures."""

import argparse
import base64
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter

from PIL import Image, ImageFilter

from .protocol import DECISIONS, call, disposition, validate_verdict, write_json


def packet(case, capture, tasks):
    source = tasks / f"{case['task']}.json"
    record = json.loads(source.read_text(encoding="utf-8"))
    if case["cluster"] not in {row["cluster_id"] for row in record["query"]["candidates"] if row["eligible_for_approach_planning"]}:
        raise ValueError(f"{case['id']} references an ineligible candidate")
    with Image.open(capture / "rgb" / f"{case['frame']}.png") as image:
        image = image.convert("RGB")
        if case.get("degradation") == "low_resolution":
            image = image.resize((12, 9), Image.Resampling.BOX).resize(image.size, Image.Resampling.BILINEAR)
            image = image.filter(ImageFilter.GaussianBlur(7))
        output = BytesIO()
        image.save(output, format="PNG")
    return {
        "instruction": record["instruction"],
        "task": {**record["parser"]["task"], "task_id": case["id"]},
        "cluster_id": case["cluster"],
        "live_rgb_png": base64.b64encode(output.getvalue()).decode("ascii"),
        "target_box_xyxy": case.get("box"),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("fixtures", "capture", "tasks", "output"):
        cli.add_argument(f"--{field}", type=Path, required=True)
    cli.add_argument("--port", type=int, default=8010)
    args = cli.parse_args()
    cases = [json.loads(line) for line in args.fixtures.read_text(encoding="utf-8").splitlines()]
    count = Counter(row["expected"] for row in cases)
    if any(count[kind] < 10 for kind in DECISIONS) or len(count) != len(DECISIONS):
        cli.error("Expected at least 10 cases of each verification decision")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    records = out / "cases"
    records.mkdir()
    health_code, health = call(args.port, "/health")
    if health_code != 200 or health["backend"] != "qwen":
        raise RuntimeError("The live Qwen verification service is not ready")
    rows = []
    for index, case in enumerate(cases, 1):
        body = packet(case, args.capture, args.tasks)
        began = perf_counter()
        code, response = call(args.port, "/verify", body)
        elapsed = perf_counter() - began
        verdict = validate_verdict(response["verdict"], case["id"], case["cluster"]) if code == 200 else None
        action = disposition(verdict, health["verification_threshold"], 0, 1)
        decision = {"finish": "verified", "try_next_candidate": "rejected", "reobserve": "uncertain"}.get(action, "invalid")
        row = {
            "case": case, "http_status": code, "response": response, "decision": decision, "latency_sec": elapsed,
        }
        write_json(records / f"{case['id']}.json", row)
        if verdict is None or decision != case["expected"]:
            (records / f"{case['id']}.png").write_bytes(base64.b64decode(body["live_rgb_png"]))
        rows.append(row)
        write_json(out / "progress.json", {"phase": "evaluating captured images", "cases_done": index, "cases_total": len(cases)})
        print(index, case["id"], case["expected"], decision, round(elapsed, 3), flush=True)
    matrix = {truth: {pred: 0 for pred in (*DECISIONS, "invalid")} for truth in DECISIONS}
    for row in rows:
        matrix[row["case"]["expected"]][row["decision"]] += 1
    valid = sum(row["http_status"] == 200 for row in rows)
    false_verified = matrix["rejected"]["verified"] + matrix["uncertain"]["verified"]
    tp = matrix["verified"]["verified"]
    durations = [row["latency_sec"] for row in rows]
    report = {
        "model": health, "case_count": len(rows), "matrix": matrix, "schema_valid": valid,
        "verified_precision": tp / max(1, tp + false_verified), "verified_recall": tp / count["verified"],
        "rejected_accuracy": matrix["rejected"]["rejected"] / count["rejected"],
        "uncertain_recall": matrix["uncertain"]["uncertain"] / count["uncertain"],
        "false_verification_count": false_verified,
        "false_verification_rate": false_verified / (count["rejected"] + count["uncertain"]),
        "latency_median_sec": median(durations), "latency_p95_sec": quantiles(durations, n=100, method="inclusive")[94],
    }
    write_json(out / "report.json", report)
    write_json(out / "progress.json", {"phase": "evaluation saved", "cases_done": len(rows), "cases_total": len(rows)})
    print(json.dumps(report, indent=2), flush=True)
    if valid != len(rows):
        raise SystemExit("At least one verification response failed schema validation")


if __name__ == "__main__":
    main()
