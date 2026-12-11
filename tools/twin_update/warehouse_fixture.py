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
    route_start = cfg["initial_world_pose"] if "visits" in cfg else cfg["viewpoints"][0]
    reset = pose_tools["reset_start"](stage, {"initial_world_pose": route_start})
    fixture["write"](session / "spawn_pose.json", reset)
    fixture["write"](session / "floor_markings.json", pose_tools["floor_markings"](stage))
    oracle_dir = session / "oracle"
    oracle_dir.mkdir()
    if "visits" in cfg:
        install_sequence(stage, app, session, fixture, spec, oracle_dir)
        return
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


def install_sequence(stage, app, session, fixture, spec, oracle_dir):
    target_bounds = add_barrel(stage, spec)
    stage.RemovePrim(ADDED)
    cases = {"addition": ["capture0", "capture1"], "removal": ["capture1", "capture2"],
             "occlusion": ["capture1", "capture3"], "unchanged": ["capture1", "capture4"]}
    fixture["write"](oracle_dir / "warehouse_navigation.json", {"scene": "warehouse_navigation", "trials": [
        {"kind": "barrel", "group": "trial00", "bbox_world_m": target_bounds, "cases": cases}]})

    def exposure(request):
        case = request["case"]
        if request["action"] != "expose" or case not in {f"capture{i}" for i in range(5)}:
            raise ValueError("Unknown sequential exposure")
        for prim in (ADDED, OCCLUDER):
            if stage.GetPrimAtPath(prim):
                stage.RemovePrim(prim)
        if case in ("capture1", "capture3", "capture4"):
            add_barrel(stage, spec)
        if case == "capture3":
            panel = UsdGeom.Cube.Define(stage, OCCLUDER)
            panel.CreateSizeAttr(1.0)
            panel.AddTranslateOp().Set(Gf.Vec3d(*spec["occluder_center_m"]))
            panel.AddScaleOp().Set(Gf.Vec3f(*spec["occluder_size_m"]))
            panel.CreateDisplayColorAttr([Gf.Vec3f(.50, .39, .28)])
        return {"applied": True}

    fixture["install"](stage, app, session, extra_action=exposure)
