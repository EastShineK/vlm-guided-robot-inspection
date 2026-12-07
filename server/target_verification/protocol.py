"""Shared response contract, decision policy and loopback HTTP client."""

import http.client
import json
import math
from pathlib import Path


DECISIONS = ("verified", "rejected", "uncertain")
ACTIONS = ("finish", "try_next_candidate", "reobserve", "abort")
EVIDENCE = ("matched_evidence", "missing_evidence", "contradicting_evidence")
FIELDS = {"schema_version", "task_id", "cluster_id", "decision", "confidence", *EVIDENCE, "recommended_next_action"}
MAX_BODY = 6 * 1024 * 1024


def validate_verdict(value, task_id, cluster_id):
    if not isinstance(value, dict) or set(value) != FIELDS:
        raise ValueError("Verdict must contain exactly the verification schema fields")
    if value["schema_version"] != "1.0" or value["task_id"] != task_id or value["cluster_id"] != cluster_id:
        raise ValueError("Verdict schema version or request identity does not match")
    if value["decision"] not in DECISIONS or value["recommended_next_action"] not in ACTIONS:
        raise ValueError("Unknown decision or recommended action")
    score = value["confidence"]
    if type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Confidence must be finite and between 0 and 1")
    for key in EVIDENCE:
        rows = value[key]
        if not isinstance(rows, list) or len(rows) > 10 or any(not isinstance(item, str) or not 1 <= len(item.strip()) <= 300 for item in rows):
            raise ValueError(f"{key} must be an array of concise observations")
    return value


def disposition(verdict, threshold, reobservations, limit):
    if verdict is None:
        return "verification_failed"
    decision = verdict["decision"]
    if decision == "verified":
        if (verdict["confidence"] >= threshold and verdict["matched_evidence"]
                and not verdict["missing_evidence"] and not verdict["contradicting_evidence"]):
            return "finish"
    if decision == "rejected" and verdict["contradicting_evidence"]:
        return "try_next_candidate"
    return "reobserve" if reobservations < limit else "abort"


def write_json(path, data):
    path = Path(path)
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def call(port, route, payload=None, timeout=60):
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode() if payload is not None else None
    if data is not None and len(data) > MAX_BODY:
        raise ValueError("Verification request exceeds size limit")
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("GET" if data is None else "POST", route, body=data,
                           headers={"Content-Type": "application/json"} if data is not None else {})
        with connection.getresponse() as response:
            contents = response.read(MAX_BODY + 1)
            if len(contents) > MAX_BODY:
                raise ValueError("Verification response exceeds size limit")
            try:
                result = json.loads(contents)
            except ValueError as error:
                raise ValueError(f"Verification returned invalid JSON (HTTP {response.status})") from error
            return response.status, result
    finally:
        connection.close()
