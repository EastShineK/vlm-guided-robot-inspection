"""Collect paired metric RGB-D in the configured industrial layouts."""

import asyncio
from datetime import datetime
import json
import math
import os
from pathlib import Path
import runpy
import time
import traceback


ROOT = Path(__file__).resolve().parents[2]
TOOL_DIR = Path(__file__).resolve().parent
EXPOSURES = ("capture0", "capture1", "capture2", "capture3", "capture4")
POSITIONS = ((-1.45, -.95, .008), (1.45, -.95, .008), (-1.45, .95, .008), (1.45, .95, .008), (0., 0., .008))
ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0"


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for attempt in range(15):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 14:
                raise
            time.sleep(.04 * (attempt + 1))


def optical_pose(center, target):
    import numpy as np

    front = np.subtract(target, center)
    front /= np.linalg.norm(front)
    right = np.cross(front, [0, 0, 1])
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((right, np.cross(front, right), front))
    pose[:3, 3] = center
    return pose


def orbit(center, target_height, train, test, distance):
    for split, count, offset in (("train", train, 0.), ("test", test, .39)):
        for index in range(count):
            angle = math.tau * index / count + offset
            radius = distance + .19 * (index % 3) + (.14 if split == "test" else 0.)
            height = (0.66, .91, 1.16)[index % 3] + (.07 if split == "test" else 0.)
            position = (center[0] + radius * math.cos(angle), center[1] + radius * math.sin(angle), height)
            yield split, optical_pose(position, (center[0], center[1], target_height))


def status(session, state, phase, **fields):
    write(session / "STATUS.json", {"state": state, "phase": phase, "updated_at":
                                    datetime.now().astimezone().isoformat(), **fields})


class Sensor:
    def __init__(self, stage, width, height, subframes):
        import omni.replicator.core as rep
        from pxr import Gf, UsdGeom

        camera = UsdGeom.Camera.Define(stage, "/World/SurveyCamera")
        camera.CreateFocalLengthAttr(13.)
        camera.CreateHorizontalApertureAttr(20.)
        camera.CreateVerticalApertureAttr(20. * height / width)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.10, 25.))
        self.placement = camera.AddTransformOp()
        self.intrinsic = {"width": width, "height": height, "fx": width * .65,
                          "fy": width * .65, "cx": width * .5, "cy": height * .5}
        self.subframes = subframes
        rep.orchestrator.set_capture_on_play(False)
        self.rep = rep
        self.product = rep.create.render_product(camera.GetPath(), (width, height))
        self.rgb = rep.annotators.get("rgb")
        self.depth = rep.annotators.get("distance_to_image_plane")
        self.rgb.attach(self.product)
        self.depth.attach(self.product)

    def close(self):
        self.rgb.detach(self.product)
        self.depth.detach(self.product)
        self.product.destroy()

    def place(self, pose):
        import numpy as np
        from pxr import Gf

        world_from_usd_camera = pose @ np.diag([1., -1., -1., 1.])
        self.placement.Set(Gf.Matrix4d(*world_from_usd_camera.T.ravel().tolist()))

    async def save(self, folder, min_depth_coverage=.5):
        import numpy as np
        from PIL import Image

        width, height = self.intrinsic["width"], self.intrinsic["height"]
        rgb_path, depth_path = folder / "rgb.png", folder / "depth.npy"
        if rgb_path.is_file() and depth_path.is_file():
            try:
                with Image.open(rgb_path) as saved:
                    size = saved.size
                    saved.verify()
                saved_depth = np.load(depth_path, mmap_mode="r", allow_pickle=False)
                if size == (width, height) and saved_depth.shape == (height, width) and saved_depth.dtype == np.float32:
                    return
            except (OSError, ValueError):
                pass
            finally:
                # Release the Windows file mapping before rewriting any incomplete frame.
                saved_depth = None
        self.store(folder, await self.observe(min_depth_coverage))

    async def observe(self, min_depth_coverage):
        import numpy as np

        await self.rep.orchestrator.step_async(rt_subframes=self.subframes, pause_timeline=True, wait_for_render=True)
        rgb = np.asarray(self.rgb.get_data())[..., :3].copy()
        depth = np.asarray(self.depth.get_data(), dtype=np.float32).squeeze().copy()
        width, height = self.intrinsic["width"], self.intrinsic["height"]
        if (rgb.shape != (height, width, 3) or depth.shape != (height, width) or rgb.std() < 4
                or np.count_nonzero(np.isfinite(depth) & (depth > .1) & (depth < 24.)) < min_depth_coverage * depth.size):
            raise ValueError("Invalid RGB-D observation")
        return rgb, depth

    def store(self, folder, observation):
        import numpy as np
        from PIL import Image

        rgb, depth = observation
        folder.mkdir(exist_ok=True)
        Image.fromarray(rgb).save(folder / "rgb.png", compress_level=2)
        np.save(folder / "depth.npy", depth, allow_pickle=False)


async def collect_scene(context, layout_class, bounds, session, config, scene, total, planned):
    from pxr import UsdGeom

    opened, error = await context.new_stage_async()
    if not opened:
        raise RuntimeError(error)
    stage = context.get_stage()
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    layout = layout_class(stage)
    layout.room(scene)
    folder = session / "sensor" / scene["id"]
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    records, trials = [], []
    training = config["training_views_per_object"]
    evaluation = config["evaluation_views_per_object"]
    sensor = Sensor(stage, *config["resolution"], config["rt_subframes"])

    async def save(group, case, view, split, pose):
        frame = f"{group}_{view:03}_{case}"
        await sensor.save(folder / "frames" / frame)
        records.append({"id": frame, "zone": group, "view": view, "case": case, "split": split,
                        "T_world_camera": pose.tolist(), "intrinsics": sensor.intrinsic})
        if len(records) == 1 or len(records) % 8 == 0:
            status(session, "running", "capturing paired RGB-D", scene=scene["id"], group=group,
                   frames=total + len(records), planned_frames=planned)

    try:
        for view, (split, pose) in enumerate(orbit((0, 0, 0), .64, training, evaluation, 3.16)):
            sensor.place(pose)
            await save("context", "reference", view, split, pose)

        for index, specification in enumerate(scene["objects"]):
            group = f"trial{index:02}"
            center = POSITIONS[index]
            path = f"/World/{group}"
            prop = layout.prop(path, center, specification)
            box = bounds(prop.GetPrim())
            occluder_path = "/World/OcclusionPanel"
            panel = layout.piece(occluder_path, (center[0], center[1] - .72, .60),
                                 (.94, .16, 1.20), (.34, .34, .32))
            trials.append({"group": group, "kind": specification["kind"], "bbox_world_m": box,
                           "cases": {"addition": [EXPOSURES[0], EXPOSURES[1]],
                                     "removal": [EXPOSURES[1], EXPOSURES[2]],
                                     "occlusion": [EXPOSURES[1], EXPOSURES[3]],
                                     "unchanged": [EXPOSURES[1], EXPOSURES[4]]}})
            for view, (split, pose) in enumerate(orbit(center, specification["size"][2] * .49,
                                                      training, evaluation, 1.46)):
                sensor.place(pose)
                for exposure, prop_visible, panel_visible in zip(EXPOSURES, (0, 1, 0, 1, 1), (0, 0, 0, 1, 0)):
                    prop.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if prop_visible else UsdGeom.Tokens.invisible)
                    panel.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if panel_visible else UsdGeom.Tokens.invisible)
                    await save(group, exposure, view, split, pose)
            stage.RemovePrim(path)
            stage.RemovePrim(occluder_path)

        write(folder / "sensor_manifest.json", {"frames": records, "coordinate_frame": "Isaac Sim world",
              "depth_convention": "optical z", "length_unit": "m", "pose_source": "preset_calibrated_camera"})
        oracle = session / "oracle"
        oracle.mkdir(exist_ok=True)
        write(oracle / f"{scene['id']}.json", {"scene": scene["id"], "trials": trials})
    finally:
        sensor.close()
    return total + len(records)


def authored_views(stage):
    import numpy as np
    from pxr import UsdGeom

    perspective = stage.GetRootLayer().customLayerData.get("cameraSettings", {}).get("Perspective", {})
    if "position" in perspective and "target" in perspective:
        position = np.asarray(perspective["position"])
        look = np.asarray(perspective["target"])
    else:
        camera = next((prim for prim in stage.Traverse() if prim.IsA(UsdGeom.Camera)), None)
        if camera is None:
            raise ValueError("The asset has no authored camera. Supply explicit preview views.")
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(camera)
        position = np.asarray(matrix.ExtractTranslation())
        look = position + 8 * np.asarray(matrix.TransformDir((0, 0, -1)))
    delta = look - position
    forward = np.array([delta[0], delta[1], 0.])
    if np.linalg.norm(forward) < .1:
        raise ValueError("The authored camera points vertically. Supply explicit preview views.")
    forward /= np.linalg.norm(forward)
    return [(position, look), (position + forward, look), (position - .8 * forward, look)]


async def collect_asset_preview(context, session, config):
    from pxr import UsdGeom

    completed = []
    rejected = []
    total = 0
    planned = sum(len(scene.get("views", [None] * 3)) for scene in config["scenes"])
    for scene in config["scenes"]:
        scene_id = scene["id"]
        source = f"{ASSET_ROOT}/{scene['asset']}"
        status(session, "running", "loading textured Isaac Sim asset", scene=scene_id, frames=total,
               planned_frames=planned, completed_scenes=completed)
        try:
            opened, error = await context.open_stage_async(source)
            if not opened:
                raise RuntimeError(error)
            stage = context.get_stage()
            if (UsdGeom.GetStageMetersPerUnit(stage), UsdGeom.GetStageUpAxis(stage)) != (1.0, UsdGeom.Tokens.z):
                raise ValueError("Asset preview expects a Z-up metric stage")
            stage.SetEditTarget(stage.GetSessionLayer())
            views = scene.get("views") or authored_views(stage)
            sensor = Sensor(stage, *config["resolution"], config["rt_subframes"])
            target = session / "preview" / scene_id
            target.mkdir(parents=True, exist_ok=True)
            captures = []
            try:
                for index, (position, look) in enumerate(views):
                    name = f"view_{index:02}"
                    pose = optical_pose(position, look)
                    sensor.place(pose)
                    await sensor.save(target / name, min_depth_coverage=.20)
                    captures.append({"id": name, "T_world_camera": pose.tolist(), "intrinsics": sensor.intrinsic})
                    total += 1
                    status(session, "running", "rendering textured asset previews", scene=scene_id, frames=total,
                           planned_frames=planned, completed_scenes=completed)
            finally:
                sensor.close()
            write(target / "views.json", {"source": source, "frames": captures})
            completed.append(scene_id)
        except Exception as error:
            rejected.append({"scene": scene_id, "error": str(error)})
            (session / f"{scene_id}_preview_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    state = "passed" if total == planned and not rejected else "review_required" if total else "failed"
    status(session, state, "textured asset previews rendered", frames=total, planned_frames=planned,
           completed_scenes=completed, rejected_scenes=rejected)


async def main():
    import omni.kit.app
    import omni.usd

    session = Path(os.environ["VRI_MULTI_SCENE_SESSION"]).resolve()
    if session.parent != (ROOT / "local_runs/twin_multi_scene").resolve():
        raise ValueError("Expected a multi-scene survey run directory")
    if (session / "STATUS.json").exists() and os.environ.get("VRI_MULTI_SCENE_RESUME") != "1":
        raise ValueError("Pass Resume to continue an existing multi-scene survey")
    config = json.loads((session / "survey_config.json").read_text(encoding="utf-8"))
    app = omni.kit.app.get_app()
    context = omni.usd.get_context()
    if config.get("asset_preview") or config.get("asset_survey"):
        try:
            if config.get("asset_preview"):
                await collect_asset_preview(context, session, config)
            else:
                entry = runpy.run_path(str(TOOL_DIR / "capture_asset_survey.py"))["capture"]
                await entry(context, session, config, Sensor, optical_pose, authored_views, status, write, ASSET_ROOT)
        finally:
            app.post_uncancellable_quit()
        return
    total = 0
    views = config["training_views_per_object"] + config["evaluation_views_per_object"]
    planned = sum((1 + len(EXPOSURES) * len(scene["objects"])) * views for scene in config["scenes"])
    status(session, "running", "preparing Isaac Sim scenes", frames=0, planned_frames=planned)
    try:
        layout = runpy.run_path(str(TOOL_DIR / "survey_scenes.py"))["Layout"]
        bounds = runpy.run_path(str(TOOL_DIR / "warehouse_fixture.py"))["bounds"]
        for scene in config["scenes"]:
            total = await collect_scene(context, layout, bounds, session, config, scene, total, planned)
        if total != planned:
            raise ValueError(f"Expected {planned} captures, got {total}")
        status(session, "passed", "paired RGB-D capture complete", frames=total, planned_frames=planned,
               scenes=len(config["scenes"]))
    except Exception:
        trace = traceback.format_exc()
        (session / "capture_error.txt").write_text(trace, encoding="utf-8")
        prior = json.loads((session / "STATUS.json").read_text(encoding="utf-8"))
        status(session, "failed", "capture stopped", detail=trace.splitlines()[-1],
               frames=prior.get("frames", total), planned_frames=planned)
        raise
    finally:
        app.post_uncancellable_quit()


asyncio.ensure_future(main())
