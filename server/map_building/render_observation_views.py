"""Audit checked camera poses with the frozen 3DGS and semantic row assignments."""

import argparse
from pathlib import Path
import re

import gsplat
import numpy as np
from PIL import Image
import torch

from server.feature_extraction.gaussian_memory import sha256
from server.feature_extraction.rgbd import read_json, write_json


def load_scene(base_path, memory, device):
    base = read_json(base_path)
    semantic = read_json(memory / "manifest.json")
    checkpoint = base_path.parent / base["checkpoint"]
    ids_path = memory / "gaussian_cluster_ids.npy"
    if (
        sha256(checkpoint) != base["checkpoint_sha256"]
        or semantic["base_checkpoint_sha256"] != base["checkpoint_sha256"]
        or semantic["gaussian_count"] != base["gaussian_count"]
        or semantic["artifact_sha256"][ids_path.name] != sha256(ids_path)
        or semantic["coordinate_frame"] != "Isaac Sim world"
    ):
        raise ValueError("The frozen model and semantic Gaussian rows do not match")
    ids = np.load(ids_path, allow_pickle=False)
    if len(ids) != base["gaussian_count"]:
        raise ValueError("Wrong semantic Gaussian count")
    splats = torch.load(checkpoint, weights_only=True, map_location="cpu")["splats"]
    if splats["means"].shape != (len(ids), 3):
        raise ValueError("Wrong checkpoint Gaussian count")
    params = tuple(t.to(device) for t in (splats["means"], splats["quats"], splats["scales"].exp(), splats["opacities"].sigmoid()))
    colors = torch.cat((splats["sh0"], splats["shN"]), dim=1).to(device)
    return base, params, colors, torch.from_numpy(ids).to(device), semantic["cluster_id_by_index"]


def load_model(base_path, memory, cluster_id, device):
    base, params, colors, ids, names = load_scene(base_path, memory, device)
    mask = ids == names.index(cluster_id)
    if not mask.any():
        raise ValueError(f"No valid Gaussian rows for {cluster_id}")
    return base, params, colors, mask


def save_image(path, tensor):
    pixels = (tensor.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    Image.fromarray(pixels).save(path)


def render(args):
    bundle = read_json(args.bundle)
    device = torch.device("cuda")
    base, scene, sh, mask = load_model(args.base_manifest, args.semantic_memory, bundle["cluster_id"], device)
    intrinsic = bundle["intrinsics"]
    w, h = intrinsic["width"], intrinsic["height"]
    if type(w) is not int or type(h) is not int or not 32 <= min(w, h) <= max(w, h) <= 1600:
        raise ValueError("Invalid image dimensions")
    names = [pose["id"] for pose in bundle["views"]]
    if not names or len(names) != len(set(names)) or any(not re.fullmatch(r"[a-z0-9_]{1,64}", name) for name in names):
        raise ValueError("Expected unique, safe observation identifiers")
    k = torch.tensor([[
        [intrinsic["fx"], 0, intrinsic["cx"]],
        [0, intrinsic["fy"], intrinsic["cy"]],
        [0, 0, 1],
    ]], device=device, dtype=torch.float32)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    target = tuple(tensor[mask] for tensor in scene)
    target_colors = torch.ones((int(mask.sum()), 1), dtype=torch.float32, device=device)
    scene_features = mask.to(torch.float32)[:, None]
    with torch.inference_mode():
        for pose in bundle["views"]:
            matrix = np.asarray(pose["T_world_camera"])
            if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
                raise ValueError("Invalid camera pose")
            view = torch.tensor(np.linalg.inv(matrix)[None], device=device, dtype=torch.float32)
            common = dict(viewmats=view, Ks=k, width=w, height=h, packed=True, near_plane=.1, far_plane=25.)
            rgb, _, _ = gsplat.rasterization(*scene, sh, sh_degree=int(sh.shape[1] ** .5) - 1, **common)
            visible, _, _ = gsplat.rasterization(*scene, scene_features, **common)
            _, isolated_alpha, _ = gsplat.rasterization(*target, target_colors, **common)
            base_name = pose["id"]
            rgb_path, mask_path = f"{base_name}_rgb.png", f"{base_name}_target_contribution.png"
            save_image(args.output / rgb_path, rgb[0])
            save_image(args.output / mask_path, visible[0, :, :, 0])
            mass, isolation = float(visible.sum()), float(isolated_alpha.sum())
            rows.append({
                "id": base_name, "visible_target_alpha_pixels": mass, "isolated_target_alpha_pixels": isolation,
                "target_alpha_visibility_fraction": min(1.0, mass / isolation) if isolation > 1e-6 else None,
                "rgb": rgb_path, "target_alpha_image": mask_path,
            })
    write_json(args.output / "report.json", {
        "source": "frozen 3DGS with composited semantic rows",
        "cluster_id": bundle["cluster_id"], "checkpoint_sha256": base["checkpoint_sha256"], "views": rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("bundle", "base-manifest", "semantic-memory", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    render(parser.parse_args())
