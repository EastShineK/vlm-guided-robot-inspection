"""Capture dense calibrated Isaac Sim color and optical depth from preset sensor poses."""

import asyncio
from datetime import datetime
import json
from pathlib import Path
import os
import runpy
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
STAGE = ("https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
         "Assets/Isaac/6.0/Isaac/Samples/ROS2/Scenario/carter_warehouse_navigation.usd")


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for attempt in range(10):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.04 * (attempt + 1))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def optical_pose(xyz, aim):
    import numpy as np

    look = np.array(aim) - np.array(xyz)
    look /= np.linalg.norm(look)
    right = np.cross(look, [0., 0., 1.])
    right /= np.linalg.norm(right)
    rotation = np.column_stack((right, np.cross(look, right), look))
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rotation, xyz
    return pose


def view_plan(settings, survey):
    import numpy as np

    context = [json.loads(row) for row in (survey / "frames.jsonl").read_text(encoding="utf-8").splitlines()]
    for i, entry in enumerate(context[::settings["context_stride"]]):
        pose = np.asarray(read(survey / entry["pose"])["matrix"])
        if i % 13 == 7:
            # Offset and tilt the independent context evaluation cameras.
            center = pose[:3, 3] + .26 * pose[:3, 0] + np.array([0., 0., .14])
            pose = optical_pose(center, center + 3 * pose[:3, 2] + [0., 0., .22])
            yield "context", "test", pose
        else:
            yield "context", "train", pose
    for kind, poses in (("train", settings["focus_training_xy"]), ("test", settings["focus_holdout_xy"])):
        for x, y in poses:
            for z in settings["sensor_heights_m"]:
                yield "focus", kind, optical_pose((x, y, z), settings["focus_target_m"])


async def capture(session, settings, survey):
    import numpy as np
    from PIL import Image
    import omni.replicator.core as rep
    import omni.usd
    from pxr import Gf, UsdGeom

    context = omni.usd.get_context()
    opened, error = await context.open_stage_async(STAGE)
    if not opened:
        raise RuntimeError(error)
    write(session / "STATUS.json", {"state": "running", "phase": "creating calibrated render products"})
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
        raise RuntimeError("Unexpected warehouse coordinate system")
    # The virtual survey rig is the sensor carrier. Keep the fixed simulator robot
    # body from appearing in an otherwise empty sensor trajectory.
    UsdGeom.Imageable(stage.GetPrimAtPath("/World/Nova_Carter_ROS")).MakeInvisible()
    camera = UsdGeom.Camera.Define(stage, "/World/CalibratedSurveyCamera")
    camera.CreateFocalLengthAttr(13.)
    camera.CreateHorizontalApertureAttr(20.)
    width, height = settings["width"], settings["height"]
    camera.CreateVerticalApertureAttr(20. * height / width)
    camera.CreateClippingRangeAttr(Gf.Vec2f(.1, 25.))
    placement = camera.AddTransformOp()
    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product(camera.GetPath(), (width, height))
    rgb = rep.annotators.get("rgb")
    depth = rep.annotators.get("distance_to_image_plane")
    rgb.attach(product)
    depth.attach(product)
    fixture = runpy.run_path(str(ROOT / "tools/twin_update/warehouse_fixture.py"))
    spec = read(ROOT / "configs/twin_update/warehouse_survey.json")["fixture"]
    removed = stage.OverridePrim(spec["removed_prim"])
    oracle = {"source": STAGE, "removed_prim": spec["removed_prim"], "removed_bbox_world_m": fixture["bounds"](removed)}
    added = fixture["ADDED"]
    views = list(view_plan(settings, survey))
    records = []
    intrinsic = {"width": width, "height": height, "fx": width * .65, "fy": width * .65,
                 "cx": width * .5, "cy": height * .5}
    for number, (zone, split, pose) in enumerate(views):
        camera_to_usd_world = pose @ np.diag([1., -1., -1., 1.])
        placement.Set(Gf.Matrix4d(*camera_to_usd_world.T.ravel().tolist()))
        for case in ("reference", "a", "b") if zone == "focus" else ("reference",):
            if stage.GetPrimAtPath(added):
                stage.RemovePrim(added)
            removed = stage.OverridePrim(spec["removed_prim"])
            removed.SetActive(case != "b")
            if case == "a":
                oracle["added_bbox_world_m"] = fixture["add_barrel"](stage, spec)
            await rep.orchestrator.step_async(rt_subframes=settings["rt_subframes"], pause_timeline=True,
                                              wait_for_render=True)
            colors = np.asarray(rgb.get_data())[..., :3].copy()
            ranges = np.asarray(depth.get_data(), dtype=np.float32).squeeze().copy()
            if (colors.shape != (height, width, 3) or ranges.shape != (height, width)
                    or colors.std() < 5 or np.count_nonzero(np.isfinite(ranges)) < width * height * .35):
                raise RuntimeError(f"Invalid RGB-D at pose {number}, case {case}")
            name = f"{number:04}_{case}"
            folder = session / "frames" / name
            folder.mkdir(parents=True)
            Image.fromarray(colors).save(folder / "rgb.png", compress_level=2)
            np.save(folder / "depth.npy", ranges, allow_pickle=False)
            records.append({"id": name, "view": number, "zone": zone, "case": case, "split": split,
                            "T_world_camera": pose.tolist(), "intrinsics": intrinsic})
            write(session / "STATUS.json", {"state": "running", "phase": "capturing calibrated high-detail RGB-D",
                  "view": number + 1, "views": len(views), "frames": len(records),
                  "resolution": [width, height], "updated_at": datetime.now().astimezone().isoformat()})
    write(session / "sensor_manifest.json", {"frames": records, "coordinate_frame": "Isaac Sim world",
          "depth_convention": "optical z", "length_unit": "m", "renderer": "RaytracedLighting"})
    (session / "oracle").mkdir()
    write(session / "oracle" / "cases.json", oracle)
    rgb.detach(product)
    depth.detach(product)
    product.destroy()
    return len(records)


async def main():
    import omni.kit.app

    session = Path(os.environ["VRI_QUALITY_SESSION"]).resolve()
    if session.parent != (ROOT / "local_runs/twin_quality").resolve() or (session / "STATUS.json").exists():
        raise ValueError("Expected a new high-detail survey run")
    write(session / "STATUS.json", {"state": "running", "phase": "loading Isaac Sim"})
    app = omni.kit.app.get_app()
    try:
        survey = Path(os.environ["VRI_TWIN_LOCAL_SURVEY"]).resolve()
        count = await capture(session, read(ROOT / "configs/twin_update/high_detail.json"), survey)
        write(session / "STATUS.json", {"state": "passed", "phase": "high-detail images and depth saved", "frames": count})
    except Exception:
        trace = traceback.format_exc()
        (session / "capture_error.txt").write_text(trace, encoding="utf-8")
        write(session / "STATUS.json", {"state": "failed", "phase": "capture stopped", "detail": trace.splitlines()[-1]})
        raise
    finally:
        app.post_uncancellable_quit()


asyncio.ensure_future(main())
