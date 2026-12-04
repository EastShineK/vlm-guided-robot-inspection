"""Deterministic retrieval of metric, evidence-linked object candidates."""

from collections import defaultdict
import hashlib
import json
from math import cos, exp, hypot, isfinite, pi, sin
from pathlib import Path

from .task_schema import DIRECTIONAL


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class SemanticMemory:
    def __init__(self, folder, base_manifest):
        self.folder = folder.resolve()
        manifest = read_json(folder / "manifest.json")
        base = read_json(base_manifest)
        clusters_path = folder / "semantic_clusters.json"
        if (
            manifest["base_manifest_sha256"] != digest(base_manifest)
            or manifest["base_checkpoint_sha256"] != base["checkpoint_sha256"]
            or manifest["gaussian_count"] != base["gaussian_count"]
            or manifest["coordinate_frame"] != base["coordinate_frame"]
            or manifest["length_unit"] != base["length_unit"]
            or base["coordinate_frame"] != "Isaac Sim world" or base["length_unit"] != "m"
            or manifest["artifact_sha256"]["semantic_clusters.json"] != digest(clusters_path)
        ):
            raise ValueError("Semantic memory and the frozen metric map do not match")
        self.checkpoint_sha256 = base["checkpoint_sha256"]
        self.cluster_sha256 = manifest["artifact_sha256"]["semantic_clusters.json"]
        self.clusters = read_json(clusters_path)
        ids = [item["cluster_id"] for item in self.clusters]
        if len(ids) != len(set(ids)) or ids != manifest["cluster_id_by_index"]:
            raise ValueError("Invalid semantic cluster index")
        for cluster in self.clusters:
            self._validate_cluster(cluster)

    def _validate_cluster(self, cluster):
        center = cluster["center_world_m"]
        low, high = cluster["bbox_world_m"]
        score = cluster["confidence"]
        if (
            len(center) != 3 or len(low) != 3 or len(high) != 3
            or not all(map(isfinite, (*center, *low, *high, score)))
            or any(not lower <= middle <= upper for lower, middle, upper in zip(low, center, high))
            or not 0 <= score <= 1 or not cluster["label"]
        ):
            raise ValueError(f"Invalid geometry or confidence for {cluster['cluster_id']}")
        for view in cluster["representative_views"]:
            for key in ("overlay", "crop"):
                path = (self.folder / view[key]).resolve()
                if not path.is_relative_to(self.folder) or not path.is_file():
                    raise ValueError(f"Missing or invalid representative image: {view[key]}")


def color_value(cluster):
    return cluster.get("color", {}).get("name")


def scored_relation(target, reference, relation, heading):
    a, b = target["bbox_world_m"], reference["bbox_world_m"]
    dx, dy, dz = (left - right for left, right in zip(target["center_world_m"], reference["center_world_m"]))
    kind = relation["type"]
    if kind in DIRECTIONAL:
        # Map heading is its +Y axis. Robot heading is its forward axis in world coordinates.
        front = cos(heading) * dx + sin(heading) * dy
        right = sin(heading) * dx - cos(heading) * dy
        directional = {"right_of": right, "left_of": -right, "in_front_of": front, "behind": -front}[kind]
        return directional / max(hypot(dx, dy), 1e-6) if directional >= 0.20 else None

    gap_x, gap_y = (max(a[0][i] - b[1][i], b[0][i] - a[1][i], 0) for i in (0, 1))
    horizontal_gap = hypot(gap_x, gap_y)
    if kind == "near":
        gap = hypot(horizontal_gap, max(a[0][2] - b[1][2], b[0][2] - a[1][2], 0))
        return exp(-gap / 1.25) if gap <= 2.25 else None
    if kind == "next_to":
        level_gap = max(a[0][2] - b[1][2], b[0][2] - a[1][2], 0)
        return exp(-horizontal_gap) if horizontal_gap <= 0.65 and level_gap <= 0.28 else None
    if kind == "on":
        vertical_gap = a[0][2] - b[1][2]
        return exp(-abs(vertical_gap)) if dz >= 0.09 and horizontal_gap <= 0.12 and abs(vertical_gap) <= 0.26 else None
    vertical_gap = b[0][2] - a[1][2]
    return exp(-horizontal_gap - max(vertical_gap, 0) / 1.5) if dz <= -0.09 and horizontal_gap <= 0.24 and -0.26 <= vertical_gap <= 2.0 else None


def query_memory(task, memory, top_k=3, *, map_yaw_world_rad=None, robot_yaw_world_rad=None):
    if not 1 <= top_k <= 5:
        raise ValueError("top_k must be within 1–5")
    query = {"task_id": task["task_id"], "status": "matched", "issues": [], "candidates": []}
    if task["unsupported_relations"] or task["intent"] is None:
        return {**query, "status": "unsupported_request", "issues": task["unsupported_relations"]}
    category = task["target"]["category"]
    if category is None:
        return {**query, "status": "ambiguous_target", "issues": ["target category is unspecified"]}
    by_label = defaultdict(list)
    for cluster in memory.clusters:
        by_label[cluster["label"]].append(cluster)
    if not by_label[category]:
        return {**query, "status": "missing_category", "issues": [category]}
    color = task["target"]["attributes"].get("color")
    matches = [cluster for cluster in by_label[category] if color is None or color_value(cluster) == color]
    if not matches:
        return {**query, "status": "no_matching_candidate", "issues": [f"no {category} with measured color {color}"]}

    references = []
    for relation in task["relations"]:
        label = relation["reference_category"]
        reference_color = relation.get("reference_color")
        available = [item for item in by_label[label] if reference_color is None or color_value(item) == reference_color]
        frame = relation.get("frame")
        heading = None
        if relation["type"] in DIRECTIONAL:
            if frame == "map" and map_yaw_world_rad is not None:
                heading = map_yaw_world_rad + pi / 2
            elif frame == "robot":
                heading = robot_yaw_world_rad
            if heading is None:
                query["issues"].append(f"{relation['type']} requires an explicit, calibrated direction frame")
                query["status"] = "needs_reference_frame"
        if not available:
            query["issues"].append("missing reference: " + " ".join(filter(None, (reference_color, label))))
            if query["status"] == "matched":
                query["status"] = "missing_reference"
        if available and (relation["type"] not in DIRECTIONAL or heading is not None):
            references.append((relation, available, heading))

    for cluster in matches:
        evidence = {"semantic": 1.0, "attribute": None, "relation": None, "confidence": cluster["confidence"]}
        used_references = []
        for relation, available, heading in references:
            supported = []
            for item in available:
                if item["cluster_id"] == cluster["cluster_id"]:
                    continue
                value = scored_relation(cluster, item, relation, heading)
                if value is not None:
                    supported.append((value, item["cluster_id"]))
            if not supported:
                break
            best, ref_id = max(supported, key=lambda item: (item[0], item[1]))
            used_references.append({"type": relation["type"], "cluster_id": ref_id, "score": round(best, 6)})
        if len(used_references) != len(references):
            continue
        if used_references:
            evidence["relation"] = sum(item["score"] for item in used_references) / len(used_references)
        if color:
            evidence["attribute"] = cluster["color"]["fraction"]
        weighted = [(value, weight) for (value, weight) in zip(evidence.values(), (0.50, 0.15, 0.25, 0.10)) if value is not None]
        score = sum(value * weight for value, weight in weighted) / sum(weight for _, weight in weighted)
        query["candidates"].append({
            "cluster_id": cluster["cluster_id"], "label": cluster["label"], "color": color_value(cluster),
            "score": round(score, 6), "evidence": evidence, "reference_matches": used_references,
            "coordinate_frame": "Isaac Sim world", "center_world_m": cluster["center_world_m"],
            "bbox_world_m": cluster["bbox_world_m"], "observation_count": cluster["observation_count"],
            "representative_views": cluster["representative_views"],
            "eligible_for_approach_planning": query["status"] == "matched",
        })
    query["candidates"].sort(key=lambda item: (-item["score"], -item["observation_count"], item["cluster_id"]))
    query["candidates"] = query["candidates"][:top_k]
    if not query["candidates"] and query["status"] == "matched":
        query["status"] = "no_matching_candidate"
        query["issues"] = ["no available cluster satisfies the geometric relations"]
    return query
