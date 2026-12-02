"""Isaac Sim --exec script for the warehouse obstacle-replanning experiment."""

import asyncio
from collections import Counter
import json
import math
import os
from pathlib import Path
import time
import traceback

import omni.kit.app
import omni.kit.viewport.utility as viewport_tools
import omni.physx
import omni.timeline
import omni.usd
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics


WAREHOUSE = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/6.0/Isaac/Samples/ROS2/Scenario/carter_warehouse_navigation.usd"
)
CARTER = "/World/Nova_Carter_ROS"
CHASSIS = CARTER + "/chassis_link"
BOX = "/World/ObstacleReplanning/Box"
CAMERA = "/World/ObstacleReplanning/Overview"
RUN = Path(os.environ["VRI_REPLANNING_SESSION"]).resolve()


def save_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


class ExperimentScene:
    def __init__(self, stage):
        self.stage = stage
        self.contacts = Counter()
        self.contact_paths = {}
        root = stage.GetPrimAtPath(CARTER)
        if not root or not stage.GetPrimAtPath(CHASSIS):
            raise RuntimeError("Nova Carter chassis missing from warehouse stage")
        bodies = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        if not bodies:
            raise RuntimeError("No Carter rigid bodies for PhysX contact reports")
        for body in bodies:
            PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)
        self.bodies = [str(p.GetPath()) for p in bodies]
        self.contact_sub = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(
            self.on_contacts
        )
        self.viewport = viewport_tools.get_active_viewport()
        self.trial = None
        self.frames = []
        self.last_capture = 0.0

    def collider_path(self, identifier):
        if identifier not in self.contact_paths:
            self.contact_paths[identifier] = str(PhysicsSchemaTools.intToSdfPath(identifier))
        return self.contact_paths[identifier]

    def on_contacts(self, headers, data):
        for header in headers:
            if header.num_contact_data == 0:
                continue
            first = self.collider_path(header.collider0)
            second = self.collider_path(header.collider1)
            first_robot = first.startswith(CARTER + "/")
            second_robot = second.startswith(CARTER + "/")
            if first_robot != second_robot:
                other = second if first_robot else first
                self.contacts[other] += header.num_contact_data

    def position(self):
        pose = omni.physx.get_physx_interface().get_rigidbody_transformation(CHASSIS)
        if not pose["ret_val"]:
            raise RuntimeError("PhysX chassis pose unavailable")
        return [float(v) for v in pose["position"]]

    def handle(self, request):
        op = request["op"]
        if op == "inspect":
            return {"world_xyz": self.position(), "contacts": dict(self.contacts), "bodies": self.bodies}
        if op == "camera":
            cx, cy = request["target_xy"]
            camera = UsdGeom.Camera.Define(self.stage, CAMERA)
            camera.CreateFocalLengthAttr(12.0)
            view = Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(cx, cy - 1.4, 4.6), Gf.Vec3d(cx, cy, 0.0), Gf.Vec3d(0, 0, 1)
            )
            UsdGeom.Xformable(camera).MakeMatrixXform().Set(view.GetInverse())
            self.viewport.camera_path = Sdf.Path(CAMERA)
            self.viewport.set_texture_resolution((960, 540))
        elif op == "clear":
            if self.stage.GetPrimAtPath(BOX):
                self.stage.RemovePrim(BOX)
        elif op == "spawn":
            if self.stage.GetPrimAtPath(BOX):
                raise RuntimeError("Previous box still present")
            cube = UsdGeom.Cube.Define(self.stage, BOX)
            cube.CreateSizeAttr(1.0)
            cube.CreateDisplayColorAttr([Gf.Vec3f(0.95, 0.21, 0.04)])
            cube.AddTranslateOp().Set(Gf.Vec3d(*request["world_xyz"]))
            cube.AddRotateZOp().Set(math.degrees(request["yaw_rad"]))
            cube.AddScaleOp().Set(Gf.Vec3f(*request["size_xyz"]))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim()).CreateCollisionEnabledAttr(True)
            return {"world_xyz": request["world_xyz"], "collider": True, "wall_ns": time.time_ns()}
        elif op == "begin":
            if self.trial is not None:
                raise RuntimeError("A trial is already recording")
            directory = (RUN / request["trial"]).resolve()
            if not directory.is_relative_to(RUN):
                raise ValueError("Trial output must be inside the session directory")
            self.trial = directory / "frames"
            self.trial.mkdir(parents=True, exist_ok=False)
            self.frames = []
            self.contacts.clear()
            self.last_capture = 0.0
        elif op == "end":
            result = {"contacts": dict(self.contacts), "frame_count": len(self.frames)}
            if self.trial is not None:
                save_json(self.trial.parent / "frame_times.json", self.frames)
            self.trial = None
            return result
        else:
            raise ValueError(f"Unknown scene operation {op}")
        return {}

    def capture(self):
        now = time.monotonic()
        if self.trial is None or now - self.last_capture < 0.2:
            return
        self.last_capture = now
        file = f"{len(self.frames):06d}.png"
        viewport_tools.capture_viewport_to_file(self.viewport, str(self.trial / file))
        self.frames.append({"file": file, "wall_ns": time.time_ns()})


async def serve():
    context = omni.usd.get_context()
    success, error = await context.open_stage_async(WAREHOUSE)
    if not success:
        raise RuntimeError(f"Could not open warehouse: {error}")
    stage = context.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    scene = ExperimentScene(stage)
    app = omni.kit.app.get_app()
    await app.next_update_async()
    omni.timeline.get_timeline_interface().play()
    save_json(RUN / "scene_ready.json", {"stage": WAREHOUSE, "reported_bodies": scene.bodies,
                                         "scene_instance_ns": time.time_ns()})
    commands = RUN / "scene_commands"
    commands.mkdir(exist_ok=True)
    handled = set()
    last_poll = 0
    while True:
        await app.next_update_async()
        scene.capture()
        now = time.monotonic()
        if now - last_poll < 0.06:
            continue
        last_poll = now
        request_path = next((p for p in commands.glob("*.request.json") if p.name not in handled), None)
        if request_path is None:
            continue
        request = json.loads(request_path.read_text(encoding="utf-8-sig"))
        handled.add(request_path.name)
        if request["op"] == "quit":
            # Experiment edits are isolated in the session layer. Skip Kit's save dialog.
            app.post_uncancellable_quit()
            return
        try:
            response = {"result": scene.handle(request)}
        except Exception:
            response = {"error": traceback.format_exc()}
        save_json(commands / (request["id"] + ".response.json"), dict(response, id=request["id"]))


async def main():
    try:
        await serve()
    except Exception:
        (RUN / "scene_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


asyncio.ensure_future(main())
