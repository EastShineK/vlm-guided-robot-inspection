"""Complete missing camera partitions while retaining the original robot captures."""

from collections import Counter
from datetime import datetime
from math import dist
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from process_job import read

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from server.inspection_evaluation.protocol import non_floor_contacts
from server.target_verification.protocol import write_json


def audit_primary_contacts(session):
    """Request cumulative contact counts without changing the warehouse exposure."""
    fixture = session / "fixture"
    if not (fixture / "fixture_001.response.json").exists():
        return
    requests = sorted(fixture.glob("quality_audit_*.request.json"))
    if requests:
        reply = requests[-1].with_name(requests[-1].name.replace(".request.", ".response."))
        if not reply.exists():
            return
    write_json(fixture / f"quality_audit_{len(requests):04}.request.json", {"action": "contacts"})


def primary_contacts(session):
    result = session / "episode_result.json"
    if result.is_file():
        return read(result)["contact_by_object"], "episode_end"
    fixture = session / "fixture"
    initial = read(fixture / "fixture_001.response.json")["contacts"]
    replies = sorted(fixture.glob("quality_audit*.response.json"), key=lambda path: path.stat().st_mtime)
    if not replies:
        raise RuntimeError("Missing cumulative contact observation for the partial survey")
    latest = replies[-1]
    delta = Counter(read(latest)["contacts"]) - Counter(initial)
    contacts = non_floor_contacts(delta, read(session / "floor_markings.json"))
    return contacts, latest.relative_to(session).as_posix()


MANIFEST = Path("sensor/sensor_manifest.json")
ORACLE = Path("oracle/warehouse_navigation.json")
CASES = {f"capture{i}" for i in range(5)}


def camera_position(row):
    return tuple(line[3] for line in row["T_world_camera"][:3])


def supplemental_observations(child, session, positions):
    """Admit complete arrivals from passed and contact-free quota-limited episodes."""
    result_path = child / "episode_result.json"
    if not result_path.is_file():
        return None
    result = read(result_path)
    if (result["contact_by_object"] or not result["views"]
            or not (result["state"] == "passed" or result.get("missing_views"))):
        return None
    if read(child / ORACLE) != read(session / ORACLE):
        raise RuntimeError(f"Warehouse identity changed in {child.name}")
    frames = read(child / MANIFEST)["frames"]
    navigation = read(child / "navigation.json")
    arrivals = {row["view"]: row for row in navigation if row.get("accepted_for_survey")}
    expected_frames = sum(1 if row.get("background_only") else 5 for row in arrivals.values())
    if len(arrivals) != result["views"] or len(frames) != expected_frames:
        raise ValueError(f"Supplemental capture counts do not match {child.name}")
    accepted_positions = []
    accepted_frames = []
    accepted_navigation = []
    for view, arrival in arrivals.items():
        if (arrival["status"] != "succeeded" or arrival["feedback_path_length_m"] < .10
                or arrival.get("contacts_after_drive") != {} or arrival.get("contacts_after_capture") != {}):
            raise ValueError(f"Arrival {view} in {child.name} lacks clean motion and capture checks")
        rows = [row for row in frames if row["view"] == view]
        cases = {"capture0"} if arrival.get("background_only") else CASES
        if (len(rows) != len(cases) or {row["case"] for row in rows} != cases
                or any(row["split"] != arrival["split"] for row in rows)):
            raise ValueError(f"Arrival {view} in {child.name} has incomplete exposures")
        point = camera_position(next(row for row in rows if row["case"] == "capture0"))
        if any(dist(point, prior) < .21 for prior in (*positions, *accepted_positions)):
            continue
        accepted_positions.append(point)
        accepted_frames.extend(rows)
        accepted_navigation.append(arrival)
    if not accepted_frames:
        return None
    return child, accepted_frames, accepted_navigation, accepted_positions


def complete(session, report):
    setup = read(session / "setup.json")
    manifest = read(session / MANIFEST)
    original = [row for row in manifest["frames"] if row["case"] == "capture0"]
    counts = Counter(row["split"] for row in original)
    required = setup["minimum_views"]
    result_path = session / "episode_result.json"
    previous_error = session / "episode_error.txt"
    quota_failure = (read(result_path).get("missing_views") if result_path.is_file() else
                     previous_error.is_file() and "Insufficient distinct Nav2 arrival poses" in previous_error.read_text(encoding="utf-8"))
    if not quota_failure:
        raise RuntimeError("The driving survey failed independently of its view quotas")
    contacts, contact_observation = primary_contacts(session)
    if contacts:
        raise RuntimeError(f"The partial survey recorded non-floor contacts: {contacts}")

    prior_runs = sorted(session.glob("supplemental_retry_*"))
    child = session / "supplemental"
    positions = [camera_position(row) for row in original]
    captures = []
    for previous in (child, *prior_runs):
        observations = supplemental_observations(previous, session, positions)
        if observations:
            captures.append(observations)
            _, _, arrivals, new_positions = observations
            counts.update(row["split"] for row in arrivals)
            positions.extend(new_positions)
    deficits = {split: max(0, minimum - counts[split]) for split, minimum in required.items()}
    if any(deficits.values()):
        if child.exists():
            previous = prior_runs[-1] if prior_runs else child
            error_log = session / "processing_error.txt"
            if error_log.is_file():
                shutil.copy2(error_log, previous / "processing_error.txt")
            child = session / f"supplemental_retry_{len(prior_runs) + 1:03}"
        route = read(ROOT / "configs/twin_update/driven_warehouse_supplement.json")
        if deficits == {"train": 1, "validation": 0, "test": 0} and captures:
            route = route["remaining_training_view"]
        report("running", "collecting the missing Nav2 viewpoints",
               {"captured": dict(counts), "missing": deficits, "capture_directory": child.name})
        launch_supplement(child, setup, route, deficits, positions)
        observations = supplemental_observations(child, session, positions)
        if observations:
            captures.append(observations)
            counts.update(row["split"] for row in observations[2])
    if any(counts[split] < minimum for split, minimum in required.items()):
        raise RuntimeError(f"Supplemental survey missed the required partition sizes: {counts}")
    merge_captures(session, manifest, captures, counts, contact_observation)


def launch_supplement(child, setup, route, deficits, positions):
    extra_setup = {**setup, **route, "minimum_views": deficits, "stop_after_minimum": True,
                   "stop_on_contact": True, "excluded_camera_positions": positions}
    child.mkdir()
    write_json(child / "supplemental_setup.json", extra_setup)
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(str(ROOT / "ros2_ws/src" / package)
                                        for package in ("rgbd_capture", "inspection_navigation"))
    pixi = shutil.which("pixi.exe")
    if not pixi or not env.get("VRI_ROS_WORKSPACE") or not env.get("VRI_ISAAC_SIM_BAT"):
        raise ValueError("Set VRI_ROS_WORKSPACE and VRI_ISAAC_SIM_BAT and put pixi.exe on PATH")
    arguments = [str(pixi), "run", "python", "-u", str(Path(__file__).with_name("capture_driven_survey.py")),
                 "--launch", "--quality", "--session", str(child), "--setup", str(child / "supplemental_setup.json")]
    with (child / "capture.out.log").open("wb") as out, (child / "capture.err.log").open("wb") as err:
        capture = subprocess.run(arguments, cwd=env["VRI_ROS_WORKSPACE"], env=env, stdout=out, stderr=err,
                                 creationflags=subprocess.CREATE_NO_WINDOW)
    if capture.returncode:
        result_path = child / "episode_result.json"
        result = read(result_path) if result_path.is_file() else {}
        detail = {key: result[key] for key in ("contact_by_object", "missing_views") if key in result}
        if not result.get("missing_views") or result.get("contact_by_object") or not result.get("views"):
            raise RuntimeError(f"{child.name} failed with exit {capture.returncode}. Details: {detail or child / 'scene_job_error.txt'}")


def merge_captures(session, manifest, captures, counts, contact_observation):
    navigation = read(session / "navigation.json")
    snapshot = session / "initial_quality_capture"
    snapshot.mkdir()
    for source in (Path("STATUS.json"), Path("navigation.json"), Path("episode_result.json"), MANIFEST):
        if (session / source).is_file():
            target = snapshot / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(session / source, target)
    survey_sources = []
    for child, extra_frames, extra_navigation, _ in captures:
        offset = max(row["view"] for row in navigation) + 1
        attempt_offset = max(row["attempt"] for row in navigation)
        for row in extra_frames:
            name = f'{row["zone"]}_{offset + row["view"]:03}_{row["case"]}'
            old = child / "sensor/frames" / row["id"]
            new = session / "sensor/frames" / name
            new.mkdir()
            for filename in ("rgb.png", "depth.npy"):
                os.link(old / filename, new / filename)
            manifest["frames"].append({**row, "id": name, "view": offset + row["view"],
                                        "source": f'{child.name}/{row["source"]}'})
        navigation.extend({**row, "view": offset + row["view"], "attempt": attempt_offset + row["attempt"],
                           "survey_session": child.name} for row in extra_navigation)
        survey_sources.append(child.name)
    write_json(session / "navigation.json", navigation)
    write_json(session / MANIFEST, manifest)
    result_path = session / "episode_result.json"
    write_json(result_path, {"state": "passed", "frames": len(manifest["frames"]),
               "views": sum(counts.values()), "training_views": counts["train"],
               "validation_views": counts["validation"], "evaluation_views": counts["test"],
               "missing_views": {}, "contact_by_object": {},
               "navigation_path_m": sum(row.get("feedback_path_length_m", 0.) for row in navigation),
               "primary_contact_observation": contact_observation, "supplemental_sources": survey_sources})
    write_json(session / "STATUS.json", {"state": "passed", "phase": "supplemental camera partitions complete",
               "detail": str(result_path), "session": str(session), "updated_at": datetime.now().astimezone().isoformat()})
