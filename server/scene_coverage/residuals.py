"""Map rendered RGB-D errors to observed warehouse surfaces using robot calibration."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from server.feature_extraction.rgbd import write_json
from server.twin_update.quality_data import image, read_manifest
from server.twin_update.train_quality import DEVICE, metric, render


def load_model(source, label):
    path = source / 'result' / label / 'scene.pt'
    return torch.load(path, weights_only=True, map_location='cpu')['splats']


def world_samples(depth, camera, k, y, x):
    z = depth[y, x]
    xyz = np.column_stack(((x - k['cx']) * z / k['fx'], (y - k['cy']) * z / k['fy'], z))
    return xyz @ camera[:3, :3].T + camera[:3, 3]


def region_ids(xyz, cart):
    floor = np.abs(xyz[:, 2]) <= .075
    inside_cart = ((xyz >= cart[0]) & (xyz <= cart[1])).all(axis=1) & ~floor
    return np.where(floor, 1, np.where(inside_cart, 2, 0))


def cart_bounds(view, box):
    frame = image(view)
    h, w = frame.depth.shape
    left, top, right, bottom = box
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError('Expected a normalized cart box in left, top, right, bottom order')
    y, x = np.mgrid[round(top*h):round(bottom*h):5, round(left*w):round(right*w):5]
    depth = frame.depth[y, x]
    valid = np.isfinite(depth) & (depth > .15) & (depth < 2.8)
    xyz = world_samples(frame.depth, frame.camera, frame.intrinsic, y[valid], x[valid])
    xyz = xyz[(xyz[:, 2] > .08) & (xyz[:, 2] < 1.25)]
    if len(xyz) < 100:
        raise ValueError('Too few robot depth returns to locate the cart')
    return np.percentile(xyz, [3, 97], axis=0) + np.array([[-.14, -.14, -.10], [.14, .14, .12]])


def rendered(model, frame):
    prediction, alpha = render(model, frame)
    return prediction.cpu().numpy(), alpha.cpu().numpy()


def save_panel(path, rgb, prediction, rgb_error, depth_error, holes):
    def heat(values, scale):
        unit = np.clip(values / scale, 0., 1.)
        return np.stack((unit, unit ** 2 * .55, np.zeros_like(unit)), axis=-1)

    images = [rgb, prediction[..., :3], heat(rgb_error, .35), heat(depth_error, 1.),
              np.repeat(holes[..., None], 3, axis=-1)]
    labels = ('Robot RGB', 'Current active model', 'RGB error (0-0.35)', 'Depth error (0-1 m)', 'Low opacity')
    panel = Image.new('RGB', (384 * len(images), 312), '#171717')
    draw = ImageDraw.Draw(panel)
    for index, (data, label) in enumerate(zip(images, labels)):
        resized = Image.fromarray(np.uint8(np.clip(data, 0, 1) * 255)).resize((384, 288), Image.Resampling.LANCZOS)
        panel.paste(resized, (index * 384, 24))
        draw.text((index * 384 + 6, 6), label, fill='white')
    panel.save(path)


@torch.inference_mode()
def diagnose(source, output, reference):
    output.mkdir()
    regression = [view for view in read_manifest(source / 'input') if view.split == 'test']
    cart_view = next((view for view in regression if view.name == reference['frame']), None)
    if cart_view is None:
        raise ValueError('Set cart_reference.frame to a held-out image containing the cart')
    cart = cart_bounds(cart_view, reference['box_xyxy'])
    model = {key: {k: value.to(DEVICE) for k, value in load_model(source, key).items()}
             for key in ('baseline', 'fixed', 'active')}
    points, ranks, regions, observations = [], [], [], []
    voxel = .16
    for index, view in enumerate(regression):
        frame = image(view)
        valid = np.isfinite(frame.depth) & (frame.depth >= .12) & (frame.depth <= 24.)
        output_rgb = frame.rgb.astype(np.float32) / 255
        prediction, alpha = rendered(model['active'], frame)
        holes = (alpha < .2) & valid
        rgb_error = np.abs(prediction[..., :3] - output_rgb).mean(axis=-1)
        depth_error = np.zeros(frame.depth.shape, dtype=np.float32)
        depth_error[valid] = np.abs(prediction[..., 3][valid] - frame.depth[valid])
        save_panel(output / f'{index:02}_{view.name}.jpg', output_rgb, prediction, rgb_error, depth_error, holes)

        y, x = np.where(valid[::8, ::8] & (frame.depth[::8, ::8] <= 12.))
        y, x = y * 8, x * 8
        xyz = world_samples(frame.depth, frame.camera, frame.intrinsic, y, x)
        region = region_ids(xyz, cart)
        score = (.45 * np.minimum(rgb_error[y, x] / .27, 1.)
                 + .35 * np.minimum(depth_error[y, x] / .40, 1.) + .20 * holes[y, x])
        points.append(xyz)
        ranks.append(score)
        regions.append(region)
        scores = {'active': metric(prediction, frame, valid)}
        for label in ('baseline', 'fixed'):
            alternative, _ = rendered(model[label], frame)
            scores[label] = metric(alternative, frame, valid)
        observations.append({'view': view.name, 'scores': scores, 'low_opacity': float(holes[valid].mean()),
                             'depth_abs_m_with_support': float(depth_error[valid & ~holes].mean())})
        print(f'Diagnosed {index + 1}/{len(regression)} {view.name}', flush=True)

    values = np.concatenate(ranks)
    groups = np.concatenate(regions)
    xyz = np.concatenate(points)
    keys, inverse, count = np.unique(np.floor(xyz / voxel).astype(int), axis=0, return_inverse=True, return_counts=True)
    value = np.bincount(inverse, values) / count
    priority = np.where(groups == 2, 2.5, np.where(groups == 1, 1.65, .55))
    weights = value * (np.bincount(inverse, priority) / count)
    keep = weights >= .13
    write_json(output / 'residual_map.json', {'voxel_m': voxel, 'cart_bounds_m': cart.tolist(),
               'source': source.name, 'regression_views': [v.name for v in regression],
               'cells': [[*key, round(weight, 5)] for key, weight in zip(keys[keep].tolist(), weights[keep].tolist())]})
    write_json(output / 'report.json', {'observations': observations, 'cart_bounds_m': cart.tolist(),
               'surface_cells': int(keep.sum()), 'planning_depth_limit_m': 12.})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--settings', type=Path, required=True)
    args = parser.parse_args()
    settings = json.loads(args.settings.read_text(encoding='utf-8'))
    diagnose(args.source, args.output, settings['cart_reference'])
