"""Score independent hand-masked RGB-D targets after all inference is written."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment

from .rgbd import bbox_gap, geometry, project, read_json, write_json


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    area = lambda low, high: float(np.maximum(high - low, 0).prod())
    intersection = area(np.maximum(a[:2], b[:2]), np.minimum(a[2:], b[2:]))
    return intersection / max(1, area(a[:2], a[2:]) + area(b[:2], b[2:]) - intersection)


def outline(rgb, reference, prediction, target, score, output):
    rgb = np.array(rgb, dtype=np.float32)
    rgb[reference] = rgb[reference] * 0.5 + np.array([45, 220, 90]) * 0.5
    rgb[prediction] = rgb[prediction] * 0.55 + np.array([250, 90, 40]) * 0.45
    image = Image.fromarray(rgb.astype(np.uint8))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 18), fill="black")
    draw.text((5, 3), f"{target['id']} | reference green | prediction orange | mask IoU {score:.2f}", fill="white")
    image.save(output)


def evaluate(capture, annotation_path, evidence, clusters, config, output):
    annotations = read_json(annotation_path)
    references = annotations["instances"]
    if len(references) != len({item["id"] for item in references}) or not 6 <= len(references) <= 10:
        raise ValueError("Evaluation requires 6–10 distinct annotated objects")
    details, diagnostics = [], []
    cluster_hits = {}
    for frame_id in sorted({item["frame_id"] for item in references} | set(annotations["negative_frames"])):
        frame = capture.load(frame_id)
        rgb, depth, _, _ = frame
        detections = read_json(evidence / "detections" / f"{frame_id}.json")["detections"]
        negatives = frame_id in annotations["negative_frames"]
        targets = [item for item in references if item["frame_id"] == frame_id]
        if negatives and targets:
            raise ValueError("A negative evaluation frame has foreground annotations")
        if negatives:
            diagnostics.append({"frame_id": frame_id, "false_positives": len(detections)})
        masks, boxes = [], []
        for item in targets:
            shape = Image.new("1", (depth.shape[1], depth.shape[0]))
            draw = ImageDraw.Draw(shape)
            for polygon in item["polygons"]:
                draw.polygon([tuple(point) for point in polygon], fill=1)
            masks.append(np.asarray(shape).astype(bool))
            boxes.append(shape.getbbox())
        scores = np.array(
            [[iou(box, item["box_xyxy"]) for item in detections] for box in boxes],
            dtype=float,
        ).reshape(len(targets), len(detections))
        rows, cols = linear_sum_assignment(-(scores + (scores >= 0.5)))
        matches = {i: j for i, j in zip(rows, cols) if scores[i, j] >= 0.5}
        for index, item in enumerate(targets):
            radius, extent = config["geometry"][item["label"]]
            reference, _ = project(masks[index], frame, config["voxel_m"], extent)
            if len(reference["xyz_world"]) < 6:
                raise ValueError(f"{item['id']} has too few reference depth points")
            reference = geometry(reference["xyz_world"])
            center = np.asarray(reference["center_world_m"])
            prediction = np.zeros_like(masks[index])
            detected = matches.get(index)
            row = {
                "id": item["id"], "frame_id": frame_id, "reference_label": item["label"],
                "reference_visible_center_world_m": center.tolist(),
                "box_iou": float(scores[index, detected]) if detected is not None else 0.0,
                "box_matched": detected is not None,
                "predicted_label": None, "detection_center_error_m": None,
            }
            if detected is not None:
                record = detections[detected]
                with Image.open(evidence / record["mask_path"]) as img:
                    prediction = np.asarray(img) > 0
                row["predicted_label"] = record["label"]
                if "center_world_m" in record:
                    row["detection_center_error_m"] = float(np.linalg.norm(center - record["center_world_m"]))
            row["mask_iou"] = float((masks[index] & prediction).sum() / (masks[index] | prediction).sum())
            row["label_correct"] = row["predicted_label"] == item["label"]
            candidates = []
            for cluster in clusters:
                distance = float(np.linalg.norm(center - cluster["center_world_m"]))
                if (
                    cluster["label"] == item["label"] and distance <= radius
                    and bbox_gap(reference["bbox_world_m"], cluster["bbox_world_m"]) <= radius * 0.30
                ):
                    candidates.append((distance, cluster["cluster_id"]))
                    cluster_hits.setdefault(cluster["cluster_id"], []).append(item["id"])
            candidates.sort()
            row["cluster_candidates"] = [cluster_id for _, cluster_id in candidates]
            row["cluster_id"] = candidates[0][1] if candidates else None
            row["cluster_center_error_m"] = candidates[0][0] if candidates else None
            row["review_image"] = f"review/{item['id']}.png"
            outline(rgb, masks[index], prediction, item, row["mask_iou"], output / row["review_image"])
            details.append(row)
        disputed = {
            j for i in range(len(targets)) for j in range(len(detections))
            if scores[i, j] >= 0.15 and j not in matches.values()
        }
        if not negatives:
            diagnostics.append({"frame_id": frame_id, "false_positives_near_annotated_boxes": len(disputed)})

    matched = [item for item in details if item["box_matched"]]
    recovered = [item for item in details if item["cluster_id"]]
    errors = [item["cluster_center_error_m"] for item in recovered]
    detection_errors = [item["detection_center_error_m"] for item in matched if item["detection_center_error_m"] is not None]
    false_positives = sum(sum(value for key, value in row.items() if key != "frame_id") for row in diagnostics)
    merges = {key: values for key, values in cluster_hits.items() if len(values) > 1}
    report = {
        "source": annotations["description"],
        "references": len(details),
        "box_iou_threshold": 0.5,
        "box_precision_near_annotated_targets_and_negative_frames": len(matched) / max(1, len(matched) + false_positives),
        "box_recall": len(matched) / len(details),
        "mask_iou_all_targets": float(np.mean([item["mask_iou"] for item in details])),
        "mask_iou_matched_boxes": float(np.mean([item["mask_iou"] for item in matched])) if matched else None,
        "label_top1_accuracy_matched_boxes": sum(item["label_correct"] for item in matched) / len(matched) if matched else None,
        "label_topk": "not measured; one canonical label per detection",
        "cluster_recall": len(recovered) / len(details),
        "duplicate_candidate_rate_per_recovered_target": sum(len(item["cluster_candidates"]) > 1 for item in recovered) / max(1, len(recovered)),
        "potential_false_merge_rate_per_matching_cluster": len(merges) / max(1, len(cluster_hits)),
        "potential_false_merges": merges,
        "cluster_visible_surface_center_error_median_m": float(np.median(errors)) if errors else None,
        "detection_visible_surface_center_error_median_m": float(np.median(detection_errors)) if detection_errors else None,
        "notes": [
            "Reference centers describe visible surfaces under hand masks, not full-object volume centroids.",
            "Precision counts unmatched detections overlapping an annotated target at IoU >= 0.15 and any detections on the selected negative frame.",
            "Unannotated objects elsewhere are not counted as false positives.",
            "Duplicate and merge rates flag spatial candidates for visual review, and do not exhaustively identify scene-wide errors.",
        ],
        "frame_diagnostics": diagnostics,
        "targets": details,
    }
    write_json(output / "report.json", report)
    return report
