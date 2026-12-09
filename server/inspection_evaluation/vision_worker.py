"""Run the pinned detector or frozen Gaussian renderer in its own environment."""

import argparse
import base64
from contextlib import redirect_stdout
from io import BytesIO
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np
from PIL import Image

def candidate(detection, points, segment_id):
    from server.feature_extraction.associate import describe_color
    from server.feature_extraction.rgbd import geometry

    return {
        "cluster_id": segment_id, "label": detection["label"],
        "confidence": float(np.clip(detection["confidence"], 0, 1)),
        "color": describe_color(points["rgb"]), **geometry(points["xyz_world"]),
        "coordinate_frame": "Isaac Sim world", "observation_count": 1,
        "representative_views": [], "box_xyxy": detection["box_xyxy"],
    }


class Detector:
    def __init__(self, config):
        from server.feature_extraction.segment_image import Segmenter

        self.config = json.loads(config.read_text(encoding="utf-8"))
        self.segment = Segmenter(self.config)

    def __call__(self, request):
        from server.feature_extraction.rgbd import project

        with Image.open(BytesIO(base64.b64decode(request["rgb"], validate=True))) as source:
            image = source.convert("RGB")
        raw = base64.b64decode(request["depth"], validate=True)
        depth = np.load(BytesIO(raw), allow_pickle=False)
        intrinsic = request["intrinsics"]
        frame = (np.asarray(image), depth, [intrinsic[k] for k in ("fx", "fy", "cx", "cy")],
                 np.asarray(request["camera"]))
        rows = []
        for index, (detection, mask) in enumerate(self.segment(image)):
            _, extent = self.config["geometry"][detection["label"]]
            points, valid = project(mask, frame, self.config["voxel_m"], extent)
            xyz = points["xyz_world"]
            if (len(xyz) >= 6 and valid >= .3 and np.ptp(xyz, axis=0).max() <= extent
                    and detection["mask_score"] >= self.config["mask_threshold"]):
                detection["confidence"] = detection["box_score"] * detection["mask_score"]
                rows.append(candidate(detection, points, f"live_{index:03}"))
        return {"candidates": rows}


class Renderer:
    def __init__(self, base, memory):
        from server.map_building.render_observation_views import load_scene
        import torch

        self.device = torch.device("cuda")
        self.base, self.scene, self.colors, self.ids, self.names = load_scene(base, memory, self.device)

    def __call__(self, request):
        import gsplat
        import torch

        index = self.names.index(request["cluster_id"])
        mask = self.ids == index
        if not mask.any():
            return {"views": [], "status": "no_gaussians"}
        intrinsic = request["intrinsics"]
        scale = .5
        width, height = round(scale * intrinsic["width"]), round(scale * intrinsic["height"])
        k = torch.tensor([[[scale * intrinsic["fx"], 0, scale * intrinsic["cx"]],
                           [0, scale * intrinsic["fy"], scale * intrinsic["cy"]],
                           [0, 0, 1]]], device=self.device, dtype=torch.float32)
        rows = []
        targets = tuple(tensor[mask] for tensor in self.scene)
        ones = torch.ones((int(mask.sum()), 1), device=self.device)
        with torch.inference_mode():
            for pose in request["views"]:
                matrix = np.asarray(pose["camera"])
                if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
                    raise ValueError("Expected a finite camera transform")
                view = torch.tensor(np.linalg.inv(matrix)[None], device=self.device, dtype=torch.float32)
                common = dict(viewmats=view, Ks=k, width=width, height=height, packed=True, near_plane=.1, far_plane=25.)
                visible, _, _ = gsplat.rasterization(*self.scene, mask.float()[:, None], **common)
                _, isolated, _ = gsplat.rasterization(*targets, ones, **common)
                mass, isolated_mass = float(visible.sum()), float(isolated.sum())
                row = {"id": pose["id"], "alpha_pixels": mass,
                       "visibility": min(1., mass / isolated_mass) if isolated_mass > 1e-6 else 0.}
                if request["rgb"]:
                    rgb, _, _ = gsplat.rasterization(*self.scene, self.colors,
                                                   sh_degree=int(self.colors.shape[1] ** .5) - 1, **common)
                    pixels = (rgb[0].clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
                    buffer = BytesIO()
                    Image.fromarray(pixels).save(buffer, format="PNG")
                    row["image"] = base64.b64encode(buffer.getvalue()).decode("ascii")
                rows.append(row)
        return {"views": rows, "status": "rendered", "checkpoint_sha256": self.base["checkpoint_sha256"]}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("worker", choices=["detector", "renderer"])
    cli.add_argument("--config", type=Path)
    cli.add_argument("--base", type=Path)
    cli.add_argument("--memory", type=Path)
    args = cli.parse_args()
    out = sys.stdout
    with redirect_stdout(sys.stderr):
        work = Detector(args.config) if args.worker == "detector" else Renderer(args.base, args.memory)
        print('{"ready":true}', file=out, flush=True)
        for line in sys.stdin:
            started = perf_counter()
            try:
                result = work(json.loads(line))
                result["latency_sec"] = perf_counter() - started
            except Exception as error:
                traceback.print_exc()
                result = {"error": str(error)}
            print(json.dumps(result, allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
