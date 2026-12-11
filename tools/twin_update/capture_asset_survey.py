"""Capture paired interventions using the original objects and materials of Isaac Sim scenes."""

import json
import math
import re
import traceback

import numpy as np
from pxr import Gf, Usd, UsdGeom


CASES = ("capture0", "capture1", "capture2", "capture3", "capture4")


def world_box(cache, prim):
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if box.IsEmpty():
        raise ValueError(f"No renderable bounds for {prim.GetPath()}")
    return np.asarray([list(box.GetMin()), list(box.GetMax())])


def donor_for(stage, cache, spec, anchor):
    if "source" in spec:
        prim = stage.GetPrimAtPath(spec["source"])
        return prim, world_box(cache, prim)
    pattern = re.compile(spec["source_pattern"], re.I)
    ranked = []
    for prim in stage.Traverse():
        name = prim.GetName()
        if not prim.IsA(UsdGeom.Xform) or not pattern.search(name) or "coll" in name.lower():
            continue
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if bounds.IsEmpty():
            continue
        box = np.array([list(bounds.GetMin()), list(bounds.GetMax())])
        size = box[1] - box[0]
        if np.any(size < .14) or np.any(size > 1.9):
            continue
        error = np.linalg.norm(np.log(np.sort(size) / np.sort(spec["size_hint_m"])))
        distance = np.linalg.norm(box.mean(0) - anchor)
        ranked.append((error + .025 * distance, str(prim.GetPath()), prim, box))
    if not ranked:
        raise ValueError(f"No suitable original USD asset for {spec['kind']}")
    return min(ranked, key=lambda item: item[:2])[2:]


def instance(stage, source, box, path, center):
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(source)
    origin = box.mean(0)
    origin[2] = box[0, 2]
    offset = Gf.Vec3d(*(np.asarray(center) - origin).tolist())
    geom = UsdGeom.Xform.Define(stage, path)
    geom.GetPrim().GetReferences().AddInternalReference(source.GetPath())
    placement = geom.AddTransformOp(opSuffix="assetSurveyPlacement")
    placement.Set(matrix * Gf.Matrix4d().SetTranslate(offset))
    geom.SetXformOpOrder([placement], resetXformStack=True)
    return geom


def visible(geom, value):
    geom.CreateVisibilityAttr().Set(UsdGeom.Tokens.inherited if value else UsdGeom.Tokens.invisible)


def sample_world(depth, pose, k):
    samples = depth[::8, ::8]
    y, x = (np.isfinite(samples) & (samples > .15) & (samples < 14.)).nonzero()
    z = samples[y, x]
    points = np.column_stack(((x * 8 - k["cx"]) * z / k["fx"], (y * 8 - k["cy"]) * z / k["fy"], z))
    return points @ pose[:3, :3].T + pose[:3, 3]


def placement_options(anchors, size, previous):
    radius = min(.8, .42 * np.hypot(*size[:2]) + .12)
    for index, (pose, points, floor) in enumerate(anchors):
        start = pose[:2, 3]
        forward = pose[:2, 2].copy()
        forward /= np.linalg.norm(forward)
        left = np.array([-forward[1], forward[0]])
        local = points[:, :2] - start
        longitudinal, lateral = local @ forward, local @ left
        floor_points = np.abs(points[:, 2] - floor) < .06
        standing = (points[:, 2] > floor + .10) & (points[:, 2] < floor + size[2] + .13)
        for reach in (2.35, 3.05, 1.75, 3.80, 4.55, 5.30, 6.15):
            for width in (0., -.70, .70, -1.35, 1.35, -2.0, 2.0):
                square_distance = (longitudinal - reach) ** 2 + (lateral - width) ** 2
                center = np.array([*(start + reach * forward + width * left), floor + .007])
                if any(np.linalg.norm(center[:2] - item[:2]) < 1. for item in previous):
                    continue
                if np.count_nonzero(floor_points & (square_distance < radius**2)) < 10:
                    continue
                if (standing & (square_distance < radius**2)).any():
                    continue
                yield center, index


def camera_plans(center, anchor, height, split, count):
    offset = anchor[:2, 3] - center[:2]
    bearing = math.atan2(offset[1], offset[0])
    # Visit a different set of angles and distances for held-out rendering.
    angles = np.linspace(-1.18, 1.18, count * 3) + (.047 if split == "test" else 0.)
    order = np.random.default_rng(418 if split == "train" else 491).permutation(len(angles))
    target = center + np.array((0., 0., max(.20, height * .50)))
    for spread, shift, setback in ((1., 0., 0.), (.53, .083, .21)):
        for index in order:
            angle = bearing + spread * angles[index] + shift
            radius = (1.6, 2.05, 2.50, 2.9)[index % 4] + setback + (.13 if split == "test" else 0.)
            camera_height = (.78, .96, 1.17)[index % 3] + (.08 if split == "test" else 0.)
            position = center + np.array((radius * math.cos(angle), radius * math.sin(angle), camera_height))
            yield position, target


def changed_pixels(before, after):
    with np.errstate(invalid="ignore"):
        supported = (before > .15) & (before < 24.) & (after > .15) & (after < 24.)
        return supported & (before - after > .08)


async def measure(sensor, target, occluder, *states):
    frames = []
    for present, covered in states:
        visible(target, present)
        visible(occluder, covered)
        frames.append(await sensor.observe(.22))
    return frames


async def capture_trial(stage, session, sensor, pose_from_look, donors, spec, openings, quotas,
                        group, targets, report, occluder_kind=None):
    source, bounds = donors[spec["kind"]]
    blocker, blocker_box = (donors.get(occluder_kind) or
                            max(donors.values(), key=lambda entry: np.prod(entry[1][1] - entry[1][0])))
    size = bounds[1] - bounds[0]
    paths = ("/World/SurveyTarget", "/World/SurveyOccluder")
    for center, anchor_index in placement_options(openings, size, targets):
        anchor = openings[anchor_index][0]
        direction = anchor[:2, 3] - center[:2]
        direction /= np.linalg.norm(direction)
        shade = center + np.array([*(.73 * direction), 0.])
        target = instance(stage, source, bounds, paths[0], center)
        occluder = instance(stage, blocker, blocker_box, paths[1], shade)
        records = []
        evidence = {"train": 0, "test": 0, "occluded": 0}
        try:
            async def paired(pose):
                sensor.place(pose)
                try:
                    missing, present = await measure(sensor, target, occluder, (False, False), (True, False))
                except ValueError:
                    return None
                support = changed_pixels(missing[1], present[1])
                if support.sum() < 350:
                    return None
                return missing, present, support

            # Check the placement against an independently rendered depth pair before staging the full trial.
            pilot = pose_from_look(anchor[:3, 3], center + [0., 0., max(.20, size[2] * .50)])
            if await paired(pilot) is None:
                continue
            group_dir = session / "frames"
            for split, quota in quotas.items():
                for position, aim in camera_plans(center, anchor, size[2], split, quota):
                    pose = pose_from_look(position, aim)
                    pair = await paired(pose)
                    if pair is None:
                        continue
                    missing, present, support = pair
                    try:
                        removed, occluded, repeated = await measure(
                            sensor, target, occluder, (False, False), (True, True), (True, False))
                    except ValueError:
                        continue
                    if changed_pixels(removed[1], present[1]).sum() < 350:
                        continue
                    view = len(records) // len(CASES)
                    for case, frame in zip(CASES, (missing, present, removed, occluded, repeated)):
                        frame_id = f"{group}_{view:03}_{case}"
                        sensor.store(group_dir / frame_id, frame)
                        records.append({"id": frame_id, "zone": group, "case": case, "view": view, "split": split,
                                        "T_world_camera": pose.tolist(), "intrinsics": sensor.intrinsic})
                    evidence[split] += 1
                    evidence["occluded"] += int((support & changed_pixels(present[1], occluded[1])).sum() >= 80)
                    report(group, len(records))
                    if evidence[split] == quota:
                        break
            oracle = {"group": group, "kind": spec["kind"], "source_prim": str(source.GetPath()),
                      "bbox_world_m": world_box(UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"]),
                                                target.GetPrim()).tolist(),
                      "capture_support": evidence,
                      "cases": {"addition": [CASES[0], CASES[1]], "removal": [CASES[1], CASES[2]],
                                "occlusion": [CASES[1], CASES[3]], "unchanged": [CASES[1], CASES[4]]}}
            targets.append(center)
            return records, oracle
        finally:
            for path in paths:
                stage.RemovePrim(path)
    raise ValueError(f"No floor placement with a visible depth change for {spec['kind']}")


async def capture(context, session, config, sensor_class, pose_from_look, authored_views, status, write, asset_root):
    quotas = {"train": config["training_views_per_object"], "test": config["evaluation_views_per_object"]}
    planned = sum(len(scene["objects"]) * sum(quotas.values()) * len(CASES) for scene in config["scenes"])
    total, complete, errors = 0, [], []
    oracle_dir = session / "oracle"
    oracle_dir.mkdir(exist_ok=True)
    for spec in config["scenes"]:
        scene_id = spec["id"]
        source = f"{asset_root}/{spec['asset']}"
        folder = session / "sensor" / scene_id
        old_manifest = folder / "sensor_manifest.json"
        previous_oracle = oracle_dir / f"{scene_id}.json"
        saved_frames, saved_trials = [], {}
        if old_manifest.is_file() and previous_oracle.is_file():
            old_oracle = json.loads(previous_oracle.read_text(encoding="utf-8"))
            saved_frames = json.loads(old_manifest.read_text(encoding="utf-8"))["frames"]
            if old_oracle.get("complete"):
                total += len(saved_frames)
                complete.append(scene_id)
                continue
            for trial in old_oracle["trials"]:
                support = trial["capture_support"]
                if all(support[key] == count for key, count in quotas.items()) and support["occluded"]:
                    saved_trials[trial["group"]] = trial
        status(session, "running", "loading original asset geometry and materials", scene=scene_id, frames=total,
               planned_frames=planned, completed_scenes=complete)
        records, trials = [], []
        placements = [np.asarray(trial["bbox_world_m"]).mean(0) for trial in saved_trials.values()]
        (folder / "frames").mkdir(parents=True, exist_ok=True)

        def report(group, extra):
            status(session, "running", "capturing visible asset interventions", scene=scene_id, group=group,
                   frames=total + len(records) + extra, planned_frames=planned, completed_scenes=complete)

        try:
            opened, error = await context.open_stage_async(source)
            if not opened:
                raise RuntimeError(error)
            stage = context.get_stage()
            if (UsdGeom.GetStageMetersPerUnit(stage), UsdGeom.GetStageUpAxis(stage)) != (1., UsdGeom.Tokens.z):
                raise ValueError("Expected a metric Z-up USD scene")
            stage.SetEditTarget(stage.GetSessionLayer())
            sensor = sensor_class(stage, *config["resolution"], config["rt_subframes"])
            try:
                openings = []
                for position, look in spec.get("anchors") or authored_views(stage):
                    pose = pose_from_look(position, look)
                    sensor.place(pose)
                    try:
                        _, depth = await sensor.observe(.22)
                    except ValueError:
                        continue
                    points = sample_world(depth, pose, sensor.intrinsic)
                    openings.append((pose, points, float(spec.get("floor_z_m", 0.))))
                if not openings:
                    raise ValueError("No usable RGB-D survey anchor")
                cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
                donors = {}
                for item in spec["objects"]:
                    try:
                        donors[item["kind"]] = donor_for(stage, cache, item, openings[0][0][:3, 3])
                    except ValueError as error:
                        errors.append({"scene": scene_id, "object": item["kind"], "error": str(error)})
                for index, item in enumerate(spec["objects"]):
                    group = f"trial{index:02}"
                    if group in saved_trials:
                        records.extend(row for row in saved_frames if row["zone"] == group)
                        trials.append(saved_trials[group])
                        report(group, 0)
                        continue
                    if item["kind"] not in donors:
                        continue
                    try:
                        captured, oracle = await capture_trial(stage, folder, sensor, pose_from_look, donors,
                                                               item, openings, quotas, group, placements, report,
                                                               spec.get("occluder_kind"))
                        records.extend(captured)
                        trials.append(oracle)
                        if any(oracle["capture_support"][key] < minimum for key, minimum in quotas.items()):
                            errors.append({"scene": scene_id, "object": item["kind"], "error": "Insufficient valid viewpoints"})
                        elif not oracle["capture_support"]["occluded"]:
                            errors.append({"scene": scene_id, "object": item["kind"], "error": "Occlusion lacked target overlap"})
                    except ValueError as error:
                        errors.append({"scene": scene_id, "object": item["kind"], "error": str(error)})
            finally:
                sensor.close()
            if records:
                write(old_manifest, {"frames": records, "source": source, "coordinate_frame": "Isaac Sim world",
                      "depth_convention": "optical z", "length_unit": "m", "pose_source": "preset_calibrated_camera"})
            scene_done = (len(records) == len(spec["objects"]) * sum(quotas.values()) * len(CASES)
                          and all(trial["capture_support"]["occluded"] for trial in trials))
            write(oracle_dir / f"{scene_id}.json", {"scene": scene_id, "trials": trials, "complete": scene_done})
            if scene_done:
                complete.append(scene_id)
            total += len(records)
        except Exception as error:
            errors.append({"scene": scene_id, "error": str(error)})
            (session / f"{scene_id}_survey_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    state = "passed" if total == planned and not errors else "review_required" if total else "failed"
    status(session, state, "official asset intervention survey finished", frames=total, planned_frames=planned,
           completed_scenes=complete, issues=errors)
