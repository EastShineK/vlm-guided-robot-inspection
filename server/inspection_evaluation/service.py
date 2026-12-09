"""Provide shared parsing, candidate retrieval, and vision over loopback."""

import argparse
from argparse import Namespace
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter

import numpy as np
from PIL import Image

from server.feature_extraction.associate import describe_color
from server.inspection_evaluation.protocol import METHODS
from server.target_verification.protocol import MAX_BODY
from server.target_verification.serve import PROMPT_VERSION, RequestHandler, Verification, VisionVerifier, open_live
from server.task_planning.query_parser import QwenParser, parse_task
from server.task_planning.semantic_query import SemanticMemory, query_memory, read_json
from server.task_planning.task_schema import parse_json

from http.server import HTTPServer


class Worker:
    def __init__(self, command, env):
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        encoding="utf-8", env=env, bufsize=1)
        try:
            if json.loads(self.process.stdout.readline()) != {"ready": True}:
                raise RuntimeError("Unexpected vision worker startup response")
        except Exception:
            self.close()
            raise

    def __call__(self, payload):
        self.process.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
        self.process.stdin.flush()
        response = json.loads(self.process.stdout.readline())
        if "error" in response:
            raise RuntimeError(response["error"])
        return response

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


def load_keyframes(evidence, capture):
    candidates, views, times = [], {}, []
    for path in sorted((evidence / "detections").glob("*.json")):
        frame = read_json(path)
        times.append(frame["runtime_sec"])
        for item in frame["detections"]:
            if not item["frame_geometry_usable"]:
                continue
            with np.load(evidence / item["points_path"], allow_pickle=False) as points:
                color = describe_color(points["rgb"])
            key = "keyframe_" + item["detection_id"]
            candidates.append({
                "cluster_id": key, "label": item["label"], "color": color,
                "confidence": item["confidence"], "center_world_m": item["center_world_m"],
                "bbox_world_m": item["bbox_world_m"], "observation_count": 1,
                "representative_views": [],
            })
            views[key] = (capture / "rgb" / (frame["frame_id"] + ".png"), item["box_xyxy"])
    if not candidates:
        raise ValueError("The survey has no usable independent keyframe detections")
    return Namespace(clusters=candidates), views, times


class Evaluation:
    def __init__(self, config, parse_config, memory, model, keyframes, workers):
        self.parser_config = parse_config
        self.model = model
        self.memory = memory
        self.verifier = Verification(memory, config, model=model)
        self.keyframes, self.keyframe_views, _ = keyframes
        self.detector, self.renderer = workers
        self.parsed = {}

    def retrieve(self, payload):
        method = METHODS[payload["method"]][0]
        key = payload["id"], payload["instruction"]
        if key not in self.parsed:
            def generate(instruction, previous):
                config = self.model.config
                try:
                    self.model.config = self.parser_config
                    return QwenParser.__call__(self.model, instruction, previous)
                finally:
                    self.model.config = config
            self.parsed[key] = parse_task(generate, *key)
        parsed = self.parsed[key]
        if parsed["task"] is None:
            return {"parser": parsed, "query": None}
        detection = None
        if method == "live":
            detection = self.detector(payload["capture"])
            source = Namespace(clusters=detection["candidates"])
        else:
            source = self.keyframes if method == "keyframe" else self.memory
        started = perf_counter()
        query = query_memory(parsed["task"], source, map_yaw_world_rad=payload["map_yaw"],
                             robot_yaw_world_rad=payload["robot_yaw"])
        return {"parser": parsed, "query": query, "latency_sec": perf_counter() - started,
                "detector_latency_sec": detection["latency_sec"] if detection else None}

    def verify(self, payload):
        method = METHODS[payload["method"]][1]
        request = payload["request"]
        candidate = payload["candidate"]
        reference = None
        if method == "none":
            reference = []
        elif candidate["cluster_id"] in self.keyframe_views:
            path, box = self.keyframe_views[candidate["cluster_id"]]
            with Image.open(path) as image:
                reference = [("REFERENCE image from a past visit", image.convert("RGB").crop(tuple(box)))]
        elif method == "gaussian":
            image = payload.get("prior_rgb")
            reference = ([("REFERENCE virtual image rendered from a past map", open_live(image))] if image else [])
        return self.verifier.verify(request, candidate=candidate, reference_images=reference)


class Handler(RequestHandler):
    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 1 <= size <= MAX_BODY or self.headers.get_content_type() != "application/json":
                raise ValueError("Expected a bounded JSON body")
            payload = parse_json(self.rfile.read(size).decode("utf-8"))
            routes = {"/retrieve": self.server.evaluation.retrieve,
                      "/verify": self.server.evaluation.verify, "/render": self.server.evaluation.renderer}
            if self.path not in routes:
                self.emit(404, {"error": "Unknown route"})
                return
            response = routes[self.path](payload)
        except Exception as error:
            self.log_error("%s", error)
            self.emit(500, {"error": str(error)})
            return
        self.emit(200, response)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "run", "base", "memory", "capture", "evidence"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--port", type=int, required=True)
    cli.add_argument("--vision-gpu", required=True)
    args = cli.parse_args()
    root = args.project
    configs = args.run / "configs"
    config = read_json(configs / "qwen_verifier.json")
    parser_config = read_json(configs / "qwen_parser.json")
    if (config["model"], config["revision"]) != (parser_config["model"], parser_config["revision"]):
        raise ValueError("This runner requires one shared pinned Qwen snapshot")
    memory = SemanticMemory(args.memory, args.base)
    model = VisionVerifier(config)
    module = ["-u", "-m", "server.inspection_evaluation.vision_worker"]
    random.seed(0)
    model.torch.manual_seed(0)
    keyframes = load_keyframes(args.evidence, args.capture)
    worker_env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.vision_gpu)
    workers = []
    try:
        workers.append(Worker([root / "envs/rx-perception/bin/python", *module, "detector",
                               "--config", configs / "open_vocab_small_v1.json"],
                              dict(worker_env, HF_HOME=str(root / "cache/hf-semantic-memory"))))
        gs_env = root / "envs/rx-gs"
        workers.append(Worker([gs_env / "bin/python", *module, "renderer", "--base", args.base, "--memory", args.memory],
                              dict(worker_env, PATH=f"{gs_env}/bin:/usr/bin:/bin", CUDA_HOME=str(gs_env),
                                   CPATH=str(gs_env / "targets/x86_64-linux/include"),
                                   LIBRARY_PATH=f"{gs_env}/targets/x86_64-linux/lib:{gs_env}/lib",
                                   TORCH_CUDA_ARCH_LIST="8.6", MAX_JOBS="6",
                                   TORCH_EXTENSIONS_DIR=str(root / "cache/torch_extensions"))))
        with HTTPServer(("127.0.0.1", args.port), Handler) as server:
            server.evaluation = Evaluation(config, parser_config, memory, model, keyframes, workers)
            server.health = {
                "state": "ready", "backend": "qwen", "model": config["model"], "revision": config["revision"],
                "prompt_version": PROMPT_VERSION, "verification_threshold": config["verification_threshold"],
                "cluster_sha256": memory.cluster_sha256, "checkpoint_sha256": memory.checkpoint_sha256,
                "keyframe_detections": len(keyframes[0].clusters), "keyframe_detection_seconds": keyframes[2],
                "model_gpu": os.environ["CUDA_VISIBLE_DEVICES"], "vision_gpu": args.vision_gpu,
            }
            print(json.dumps(server.health), flush=True)
            server.serve_forever()
    finally:
        for worker in reversed(workers):
            worker.close()


if __name__ == "__main__":
    main()
