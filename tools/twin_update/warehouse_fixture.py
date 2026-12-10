"""Apply private USD interventions and export a separate scoring oracle."""

import json
from pathlib import Path
import runpy

from pxr import Gf, Usd, UsdGeom, UsdPhysics


ADDED = "/World/TwinTrialNewObject"
OCCLUDER = "/World/TwinTrialOccluder"


def bounds(prim):
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    bbox = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if bbox.IsEmpty():
        raise RuntimeError(f"No bounds for {prim.GetPath()}")
    return [list(bbox.GetMin()), list(bbox.GetMax())]


def add_barrel(stage, spec):
    source = stage.GetPrimAtPath(spec["added_template_prim"])
    lo, hi = bounds(source)
    x, y = spec["added_center_xy"]
    shift = Gf.Vec3d(x - (lo[0] + hi[0]) / 2, y - (lo[1] + hi[1]) / 2, .007 - lo[2])
    matrix = UsdGeom.XformCache().GetLocalToWorldTransform(source)
    geom = UsdGeom.Xform.Define(stage, ADDED)
    geom.GetPrim().GetReferences().AddInternalReference(source.GetPath())
    placement = geom.AddTransformOp(opSuffix="twinPlacement")
    placement.Set(matrix * Gf.Matrix4d().SetTranslate(shift))
    geom.SetXformOpOrder([placement], resetXformStack=True)
    return bounds(geom.GetPrim())


def install(stage, app, session):
    tools = Path(__file__).resolve().parents[1]
    pose_tools = runpy.run_path(str(tools / "inspection_evaluation/warehouse_fixture.py"))
    fixture = runpy.run_path(str(tools / "active_reobservation/warehouse_fixture.py"))
    cfg = json.loads((session / "setup.json").read_text(encoding="utf-8"))
    spec = cfg["fixture"]
    reset = pose_tools["reset_start"](stage, {"initial_world_pose": cfg["viewpoints"][0]})
    fixture["write"](session / "spawn_pose.json", reset)
    fixture["write"](session / "floor_markings.json", pose_tools["floor_markings"](stage))
    oracle_dir = session / "oracle"
    oracle_dir.mkdir()
    old_bbox = bounds(stage.GetPrimAtPath(spec["removed_prim"]))
    cases = {"a": {"operation": "add", "label": "barrel"}, "b": {"operation": "remove", "label": "fire extinguisher",
             "prim": spec["removed_prim"], "bbox_world_m": old_bbox},
             "c": {"operation": "none", "transient_occlusion": True, "occluded_bbox_world_m": old_bbox},
             "d": {"operation": "none"}}

    def change(request):
        serial, view = request["case"], request["view"]
        if serial not in {"reference", *cases} or view not in range(len(cfg["viewpoints"])):
            raise ValueError("Unknown trial exposure")
        for path in (ADDED, OCCLUDER):
            if stage.GetPrimAtPath(path):
                stage.RemovePrim(path)
        target = stage.OverridePrim(spec["removed_prim"])
        target.SetActive(serial != "b")
        if serial == "a":
            cases["a"].update(prim=ADDED, bbox_world_m=add_barrel(stage, spec))
        if serial == "c" and view == 0 and not cfg.get("preserve_holdout_visibility"):
            cube = UsdGeom.Cube.Define(stage, OCCLUDER)
            cube.CreateSizeAttr(1.0)
            cube.AddTranslateOp().Set(Gf.Vec3d(*spec["occluder_center_m"]))
            cube.AddScaleOp().Set(Gf.Vec3d(*spec["occluder_size_m"]))
            cube.CreateDisplayColorAttr([Gf.Vec3f(.50, .39, .28)])
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        fixture["write"](oracle_dir / "cases.json", cases)
        return {"applied": True}

    fixture["install"](stage, app, session, extra_action=change)
