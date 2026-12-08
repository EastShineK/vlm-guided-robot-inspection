"""Install a robot-mounted pinhole camera and timestamped TF in the warehouse session."""

import asyncio
import json
import os
from pathlib import Path
import runpy
import traceback

import carb
import omni.graph.core as og
import omni.kit.app
import omni.timeline
import omni.usd
from pxr import Gf, Sdf, UsdGeom


RUN = Path(os.environ["VRI_RGBD_CAPTURE_SESSION"])
WAREHOUSE = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/6.0/Isaac/Samples/ROS2/Scenario/carter_warehouse_navigation.usd"
)
CHASSIS = "/World/Nova_Carter_ROS/chassis_link"
HAWK = CHASSIS + "/sensors/front_hawk/left/camera_left"


def setup_camera(stage, cfg):
    if not stage.GetPrimAtPath(HAWK).IsA(UsdGeom.Camera):
        raise RuntimeError(f"Front Hawk mount is unavailable: {HAWK}")
    camera = UsdGeom.Camera.Define(stage, HAWK + "/RgbdPinholeCamera")
    camera.CreateProjectionAttr(UsdGeom.Tokens.perspective)
    camera.CreateFocalLengthAttr(cfg["focal_length_mm"])
    aperture = cfg["horizontal_aperture_mm"]
    camera.CreateHorizontalApertureAttr(aperture)
    camera.CreateVerticalApertureAttr(aperture * cfg["height"] / cfg["width"])
    camera.CreateClippingRangeAttr(Gf.Vec2f(*cfg["clipping_m"]))
    sensor = camera.GetPrim()
    sensor.ApplyAPI("OmniSensorAPI")
    tick = sensor.GetAttribute("omni:sensor:tickRate")
    if tick:
        tick.Set(cfg["tick_hz"])
    optical = UsdGeom.Xform.Define(stage, str(camera.GetPath()) + "/" + cfg["optical_frame"])
    # USD camera axes are right/up/back. ROS optical axes are right/down/forward.
    optical.AddRotateXOp().Set(180.0)
    base = UsdGeom.Xform.Define(stage, CHASSIS + "/" + cfg["base_frame"])
    cache = UsdGeom.XformCache()
    optical_in_base = cache.GetLocalToWorldTransform(optical.GetPrim()) * (
        cache.GetLocalToWorldTransform(base.GetPrim()).GetInverse()
    )
    return camera, optical, base, [[float(optical_in_base[c][r]) for c in range(4)] for r in range(4)]


def setup_graph(camera, optical, base, cfg):
    names = [
        ("Tick", "omni.graph.action.OnPlaybackTick"),
        ("Once", "isaacsim.core.nodes.OgnIsaacRunOneSimulationFrame"),
        ("Clock", "isaacsim.core.nodes.IsaacReadSimulationTime"),
        ("Context", "isaacsim.ros2.bridge.ROS2Context"),
        ("Render", "isaacsim.core.nodes.IsaacCreateRenderProduct"),
        ("RGB", "isaacsim.ros2.bridge.ROS2CameraHelper"),
        ("Depth", "isaacsim.ros2.bridge.ROS2CameraHelper"),
        ("Info", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
        ("TF", "isaacsim.ros2.bridge.ROS2PublishTransformTree"),
    ]
    fields = [
        ("Render.inputs:cameraPrim", [camera.GetPath()]),
        ("Render.inputs:width", cfg["width"]),
        ("Render.inputs:height", cfg["height"]),
        ("RGB.inputs:type", "rgb"),
        ("Depth.inputs:type", "depth"),
        ("TF.inputs:targetPrims", [optical.GetPath(), base.GetPath()]),
    ]
    links = [
        ("Tick.outputs:tick", "Once.inputs:execIn"),
        ("Once.outputs:step", "Render.inputs:execIn"),
        ("Tick.outputs:tick", "TF.inputs:execIn"),
        ("Clock.outputs:simulationTime", "TF.inputs:timeStamp"),
        ("Context.outputs:context", "TF.inputs:context"),
    ]
    for name, topic in (("RGB", "rgb_topic"), ("Depth", "depth_topic"), ("Info", "info_topic")):
        fields.extend([
            (name + ".inputs:topicName", cfg[topic]),
            (name + ".inputs:frameId", cfg["optical_frame"]),
        ])
        links.extend([
            ("Render.outputs:execOut", name + ".inputs:execIn"),
            ("Render.outputs:renderProductPath", name + ".inputs:renderProductPath"),
            ("Context.outputs:context", name + ".inputs:context"),
        ])
    keys = og.Controller.Keys
    og.Controller.edit({"graph_path": "/World/RgbdCameraPublishers", "evaluator_name": "execution"}, {
        keys.CREATE_NODES: names, keys.SET_VALUES: fields, keys.CONNECT: links,
    })


async def main():
    try:
        cfg = json.loads((RUN / "camera_config.json").read_text(encoding="utf-8-sig"))
        context = omni.usd.get_context()
        opened, error = await context.open_stage_async(WAREHOUSE)
        if not opened:
            raise RuntimeError(error)
        stage = context.get_stage()
        stage.SetEditTarget(stage.GetSessionLayer())
        if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
            raise ValueError("Warehouse must use metre stage units and Z-up")
        carb.settings.get_settings().set_bool("/rtx/post/motionblur/enabled", False)
        camera, optical, base, extrinsic = setup_camera(stage, cfg)
        setup_graph(camera, optical, base, cfg)
        app = omni.kit.app.get_app()
        fixture_script = os.environ.get("VRI_WAREHOUSE_FIXTURE")
        if fixture_script:
            runpy.run_path(fixture_script)["install"](stage, app, RUN)
        await app.next_update_async()
        omni.timeline.get_timeline_interface().play()
        temporary = RUN / "scene_ready.tmp"
        temporary.write_text(json.dumps(dict(
            warehouse=WAREHOUSE, camera_prim=str(camera.GetPath()), world_frame=cfg["world_frame"],
            stage_up_axis="Z", T_base_camera=extrinsic, sensor_tick_attribute=bool(
                camera.GetPrim().GetAttribute("omni:sensor:tickRate")),
        ), indent=2), encoding="utf-8")
        temporary.replace(RUN / "scene_ready.json")
        while not (RUN / "quit.request").is_file():
            await app.next_update_async()
        app.post_uncancellable_quit()
    except Exception:
        (RUN / "scene_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


asyncio.ensure_future(main())
