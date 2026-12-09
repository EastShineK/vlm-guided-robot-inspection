"""Collect evaluator-only USD facts and install the warehouse obstacle fixture."""

import json
from math import atan2, degrees, isfinite
from pathlib import Path
import re
import runpy

from pxr import Gf, Usd, UsdGeom


def reset_start(stage, public):
    x, y, yaw = public["initial_world_pose"]
    if not all(map(isfinite, (x, y, yaw))):
        raise ValueError("The frozen start must be finite")
    robot = stage.GetPrimAtPath("/World/Nova_Carter_ROS")
    chassis = stage.GetPrimAtPath("/World/Nova_Carter_ROS/chassis_link")
    cache = UsdGeom.XformCache()
    original = cache.GetLocalToWorldTransform(chassis)
    current = original.ExtractTranslation()
    forward = original.TransformDir(Gf.Vec3d(1, 0, 0))
    current_yaw = atan2(forward[1], forward[0])
    shift = (Gf.Matrix4d().SetTranslate(Gf.Vec3d(-current[0], -current[1], 0))
             * Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), degrees(yaw - current_yaw)))
             * Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y, 0)))
    transform = UsdGeom.Xformable(robot)
    move = transform.AddTransformOp(opSuffix="evaluationStart")
    move.Set(cache.GetLocalToWorldTransform(robot) * shift)
    transform.SetXformOpOrder([move], resetXformStack=True)
    updated = UsdGeom.XformCache().GetLocalToWorldTransform(chassis)
    heading = updated.TransformDir(Gf.Vec3d(1, 0, 0))
    return {"requested_world_pose": [x, y, yaw], "chassis_world_xyz": list(updated.ExtractTranslation()),
            "chassis_yaw_rad": atan2(heading[1], heading[0])}


def floor_markings(stage):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    markings = {}
    for prim in stage.Traverse():
        if not prim.GetName().startswith("SM_FloorDecal_") or not prim.IsA(UsdGeom.Xform):
            continue
        bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if not bounds.IsEmpty():
            lo, hi = bounds.GetMin()[2], bounds.GetMax()[2]
            if -.02 <= lo <= hi <= .02:
                markings[str(prim.GetPath())] = [lo, hi]
    return markings


def install(stage, app, session):
    fixture = Path(__file__).resolve().parents[1] / "active_reobservation/warehouse_fixture.py"
    workers = runpy.run_path(str(fixture))
    if (session / "catalog.request").is_file():
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        rows = []
        for prim in stage.Traverse():
            name = str(prim.GetPath())
            if name.startswith("/World/Nova_Carter") or not prim.IsA(UsdGeom.Xform):
                continue
            refs = [ref.assetPath for spec in prim.GetPrimStack()
                    for ref in spec.referenceList.GetAppliedItems() if ref.assetPath]
            if not refs and not re.search(r"barrel|drum|exting|forklift|pallet|carton|box|rack|crate|bin", name, re.I):
                continue
            bounds = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if not bounds.IsEmpty():
                rows.append({"prim": name, "assets": list(dict.fromkeys(refs)),
                             "bbox_world_m": [list(bounds.GetMin()), list(bounds.GetMax())]})
        workers["write"](session / "oracle_catalog.json", rows)
    else:
        public = json.loads((session / "episode_request.json").read_text(encoding="utf-8"))["trial"]["public"]
        workers["write"](session / "spawn_pose.json", reset_start(stage, public))
        workers["write"](session / "floor_markings.json", floor_markings(stage))
    workers["install"](stage, app, session)
