"""Regression checks for evidence gating, request handling and live projection."""

import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from tools.target_verification.live_geometry import map_alignment, project_hint
from .protocol import call, disposition, validate_verdict
from .serve import Verification, live_crop


def verdict(decision="verified"):
    return {
        "schema_version": "1.0", "task_id": "sample", "cluster_id": "cluster_1", "decision": decision,
        "confidence": 0.9, "matched_evidence": ["red cylinder"], "missing_evidence": [],
        "contradicting_evidence": [], "recommended_next_action": "finish",
    }


def png(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


class VerificationTest(unittest.TestCase):
    def test_identity_and_confidence_are_validated(self):
        with self.assertRaises(ValueError):
            validate_verdict(verdict(), "different", "cluster_1")
        for value in (True, -0.4, float("nan")):
            with self.assertRaises(ValueError):
                validate_verdict({**verdict(), "confidence": value}, "sample", "cluster_1")
        with self.assertRaises(ValueError):
            validate_verdict({**verdict(), "coordinates": [1, 2]}, "sample", "cluster_1")

    def test_evidence_gates_finish_despite_model_action(self):
        base = verdict()
        self.assertEqual(disposition(base, .75, 0, 1), "finish")
        self.assertEqual(disposition({**base, "missing_evidence": ["no color visible"]}, .75, 0, 1), "reobserve")
        self.assertEqual(disposition({**base, "decision": "uncertain"}, .75, 1, 1), "abort")
        self.assertEqual(disposition({**base, "decision": "rejected", "contradicting_evidence": ["blue"]}, .75, 0, 1), "try_next_candidate")
        self.assertEqual(disposition(None, .75, 0, 1), "verification_failed")

    def test_image_hint_is_bounded(self):
        image = Image.new("RGB", (100, 80))
        with self.assertRaises(ValueError):
            live_crop(image, [1, 0, 101, 40])
        self.assertIsNone(live_crop(image, [1, 0, 3, 40]))
        self.assertEqual(live_crop(image, [10, 20, 30, 40]).size, (50, 60))

    def test_service_retries_once_and_normalizes_decision_alias(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            image = Image.new("RGB", (64, 64))
            image.save(path / "reference.png")
            memory = SimpleNamespace(folder=path, clusters=[
                {"cluster_id": "cluster_1", "label": "fire extinguisher", "representative_views": [{"crop": "reference.png"}]},
            ])
            predictions = iter([
                "invalid", json.dumps({**verdict("reject"), "contradicting_evidence": ["blue box"]}),
                json.dumps({**verdict("finish"), "recommended_next_action": "none"}),
                json.dumps({**verdict("finish"), "recommended_next_action": "none", "missing_evidence": ["color"]}),
            ])
            service = Verification(memory, {"verification_threshold": .75}, model=lambda *_: next(predictions))
            task = {
                "schema_version": "1.0", "task_id": "sample", "intent": "find",
                "target": {"category": "fire extinguisher", "attributes": {"color": "red"}},
                "relations": [], "unsupported_relations": [], "required_evidence": ["red"], "max_reobservations": 0,
            }
            request = {"instruction": "Find a red fire extinguisher", "task": task,
                       "cluster_id": "cluster_1", "live_rgb_png": png(image)}
            result = service.verify(request)
            self.assertEqual(len(result["attempts"]), 2)
            self.assertEqual(result["verdict"]["decision"], "rejected")
            self.assertEqual(result["policy_action"], "try_next_candidate")
            self.assertEqual(len(result["image_roles"]), 2)
            self.assertEqual(service.verify(request)["policy_action"], "finish")
            self.assertEqual(service.verify(request)["policy_action"], "abort")

    def test_map_alignment_and_camera_frustum(self):
        world = np.eye(4)
        world[:2, 3] = [1, -2]
        self.assertEqual(map_alignment(world, np.eye(4)), [1, -2, 0])
        candidate = {"bbox_world_m": [[-.1, -.1, 2], [.1, .1, 2.3]], "center_world_m": [0, 0, 2.15]}
        intrinsics = dict(fx=200, fy=200, cx=100, cy=100, width=200, height=200)
        self.assertEqual(project_hint(candidate, np.eye(4), intrinsics)["box_xyxy"], [90, 90, 110, 110])
        camera = np.eye(4)
        camera[2, 3] = 3
        self.assertIsNone(project_hint(candidate, camera, intrinsics))
        camera[2, 3] = 0
        camera[0, 3] = 6
        self.assertIsNone(project_hint(candidate, camera, intrinsics))

    def test_http_client_times_out_without_a_verdict(self):
        finish = Event()

        class SlowHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                finish.wait(timeout=1)

        with HTTPServer(("127.0.0.1", 0), SlowHandler) as service:
            worker = Thread(target=service.handle_request)
            worker.start()
            try:
                with self.assertRaises(TimeoutError):
                    call(service.server_port, "/health", timeout=.05)
                self.assertEqual(disposition(None, .75, 0, 1), "verification_failed")
            finally:
                finish.set()
                worker.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
