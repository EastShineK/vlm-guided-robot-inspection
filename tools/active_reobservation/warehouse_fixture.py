"""Supply an occluder and non-floor robot contact counts in the session layer."""

import asyncio
from collections import Counter
import json
from math import isfinite
import time

import omni.physx
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics


CARTER = "/World/Nova_Carter_ROS"
FIXTURE = "/World/VerificationOccluder"


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


async def serve(stage, app, session, extra_action=None):
    root = stage.GetPrimAtPath(CARTER)
    bodies = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if not bodies:
        raise RuntimeError("Carter rigid bodies are unavailable")
    for body in bodies:
        PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)
    contacts = Counter()
    paths = {}

    def path(identifier):
        if identifier not in paths:
            paths[identifier] = str(PhysicsSchemaTools.intToSdfPath(identifier))
        return paths[identifier]

    def on_contacts(headers, _):
        for header in headers:
            if not header.num_contact_data:
                continue
            first, second = path(header.actor0), path(header.actor1)
            if first.startswith(CARTER) == second.startswith(CARTER):
                continue
            other = second if first.startswith(CARTER) else first
            if "groundplane" not in other.lower() and "/ground/" not in other.lower():
                contacts[other] += 1

    subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(on_contacts)
    bridge = session / "fixture"
    bridge.mkdir(exist_ok=True)
    write(bridge / "ready.json", {"body_count": len(bodies), "method": "PhysX non-floor contact reports"})
    processed = set()
    last_poll = 0.0
    while not (session / "quit.request").is_file():
        await app.next_update_async()
        now = time.monotonic()
        if now - last_poll < 0.08:
            continue
        last_poll = now
        for request in sorted(bridge.glob("*.request.json")):
            if request.name in processed:
                continue
            processed.add(request.name)
            reply = request.with_name(request.name.replace(".request.json", ".response.json"))
            try:
                cfg = json.loads(request.read_text(encoding="utf-8"))
                action = cfg["action"]
                if extra_action is not None and action not in ("clear", "spawn", "contacts"):
                    write(reply, extra_action(cfg))
                    continue
                if action in ("clear", "spawn") and stage.GetPrimAtPath(FIXTURE):
                    stage.RemovePrim(FIXTURE)
                if action == "spawn":
                    center, size = cfg["world_center_m"], cfg["size_m"]
                    if len(center) != 3 or len(size) != 3 or not all(map(isfinite, (*center, *size))) or min(size) <= 0:
                        raise ValueError("Invalid occluder bounds")
                    cube = UsdGeom.Cube.Define(stage, Sdf.Path(FIXTURE))
                    cube.CreateSizeAttr(1.0)
                    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
                    cube.AddScaleOp().Set(Gf.Vec3d(*size))
                    cube.CreateDisplayColorAttr([Gf.Vec3f(0.50, 0.39, 0.28)])
                    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
                elif action not in ("clear", "contacts"):
                    raise ValueError("Unsupported fixture operation")
                write(reply, {"contacts": dict(contacts), "fixture_present": bool(stage.GetPrimAtPath(FIXTURE))})
            except Exception as error:
                write(reply, {"error": str(error)})
    del subscription


def install(stage, app, session, extra_action=None):
    async def run():
        try:
            await serve(stage, app, session, extra_action)
        except Exception as error:
            (session / "fixture_error.txt").write_text(str(error), encoding="utf-8")
            raise
    asyncio.ensure_future(run())
