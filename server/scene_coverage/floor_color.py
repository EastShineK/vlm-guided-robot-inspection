"""Refine only visible floor appearance and evaluate it at independent robot poses."""

import argparse
from datetime import datetime, timezone
from functools import lru_cache
import json
from math import cos, isfinite, pi
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from server.feature_extraction.gaussian_memory import sha256
from server.feature_extraction.rgbd import write_json
from server.scene_coverage.density_study import checkpoint
from server.scene_coverage.quality_refinement import masks, read
from server.twin_update.quality_data import image, read_manifest
from server.twin_update.train_quality import DEVICE, mean_metrics, metric, preview, render, save_checkpoint
from tools.scene_coverage.coverage import near_pose
from tools.scene_coverage.floor_geometry import floor_pixels, on_floor


COLOR_KEYS = ('sh0', 'shN')


def sensor_views(prior, sweep, density):
    base = read_manifest(prior / 'input')
    recent = read_manifest(sweep / 'quality_input')
    cart = read_manifest(density / 'cart_input')
    train = [row for row in base if row.group == 'baseline' and row.split == 'train']
    train += [row for row in recent + cart if row.group == 'residual' and row.split == 'train']
    regression = [row for row in recent if row.split == 'test']
    sweep_protocol = read(sweep / 'quality_followup.json')
    expected_regression = sum(route['count'] for route in sweep_protocol['evaluation_routes'])
    if not train or len(regression) != expected_regression:
        raise ValueError('The robot training or regression partition is incomplete')
    return train, regression, base + recent + cart


def color_crops(views, region):
    candidates = []
    for view in views:
        k = dict(view.k)
        depth = np.load(view.depth, mmap_mode='r', allow_pickle=False)
        y, x = floor_pixels(depth, np.asarray(view.camera), k, region, stride=16)
        if len(y) >= 45:
            candidates.append((view, y, x))
    if len(candidates) < 4:
        raise ValueError('Too few training views contain the requested robot-observed floor')
    return candidates


@lru_cache(maxsize=24)
def full_mask(view, region_key):
    region = json.loads(region_key)
    frame = image(view)
    y, x = floor_pixels(frame.depth, frame.camera, frame.intrinsic, region)
    mask = np.zeros_like(frame.depth, dtype=bool)
    mask[y, x] = True
    return mask


def sample(crops, rng, region_key):
    view, y, x = crops[int(rng.integers(len(crops)))]
    i = rng.integers(len(y))
    frame = image(view)
    dh, dw = 384, 576
    y0 = int(np.clip(y[i] - dh // 2, 0, frame.depth.shape[0] - dh))
    x0 = int(np.clip(x[i] - dw // 2, 0, frame.depth.shape[1] - dw))
    window = (y0, y0 + dh, x0, x0 + dw)
    target = torch.as_tensor(np.ascontiguousarray(frame.rgb[y0:y0 + dh, x0:x0 + dw]), device=DEVICE).float() / 255.
    marked = full_mask(view, region_key)[y0:y0 + dh, x0:x0 + dw]
    valid = torch.as_tensor(np.ascontiguousarray(marked), device=DEVICE)
    return frame, window, target, valid


def edge_loss(rgb, target, valid):
    x_ok = valid[:, 1:] & valid[:, :-1]
    y_ok = valid[1:] & valid[:-1]
    dx = torch.diff(rgb, dim=1) - torch.diff(target, dim=1)
    dy = torch.diff(rgb, dim=0) - torch.diff(target, dim=0)
    x_err = (dx.abs().mean(-1) * x_ok).sum() / x_ok.sum().clamp_min(1)
    y_err = (dy.abs().mean(-1) * y_ok).sum() / y_ok.sum().clamp_min(1)
    return .5 * (x_err + y_err)


def fit(initial, train, supplement, cfg, output, status, smoke):
    output.mkdir()
    region = cfg['region']
    cart = np.asarray(cfg['cart_bounds_m'])
    xyz = initial['means'].numpy()
    protected = ((xyz[:, :2] >= cart[0, :2] - .16) & (xyz[:, :2] <= cart[1, :2] + .16)).all(axis=1)
    idx = np.flatnonzero(on_floor(xyz, region) & ~protected)
    if len(idx) < 1000:
        raise ValueError('Too few Gaussians on the qualified floor surface')
    rows = torch.as_tensor(idx, device=DEVICE)
    scene = {key: value.to(DEVICE) for key, value in initial.items()}
    patches = {key: torch.nn.Parameter(scene[key].index_select(0, rows)) for key in COLOR_KEYS}
    anchors = {key: value.detach().clone() for key, value in patches.items()}
    rates = {'sh0': .0011, 'shN': .00012}
    optimizer = torch.optim.Adam([{'params': [patches[key]], 'lr': rate, 'name': key} for key, rate in rates.items()], eps=1e-10)
    steps = 4 if smoke else cfg['steps']
    rng = np.random.default_rng(241)
    plan = color_crops(train, region)
    extra = color_crops(supplement, region) if supplement else []
    region_key = json.dumps(region, sort_keys=True)
    started = monotonic()
    trace = []
    for step in range(1, steps + 1):
        frame, window, targets, valid = sample(extra if extra and rng.random() < .4 else plan, rng, region_key)
        splats = {**scene, **{key: scene[key].index_copy(0, rows, patches[key]) for key in COLOR_KEYS}}
        rgb, _ = render(splats, frame, window)
        rgb = rgb[..., :3]
        mean_error = ((rgb - targets).abs().mean(-1) * valid).sum() / valid.sum().clamp_min(1)
        regularization = sum((value - anchors[key]).abs().mean() for key, value in patches.items())
        loss = mean_error + .3 * edge_loss(rgb, targets, valid) + .003 * regularization
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        factor = .15 + .85 * .5 * (1 + cos(pi * step / steps))
        for group in optimizer.param_groups:
            group['lr'] = rates[group['name']] * factor
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            value = float(loss.detach())
            if not isfinite(value):
                raise ValueError('Non-finite floor color loss')
            row = {'step': step, 'steps': steps, 'loss': value, 'editable_gaussians': len(idx),
                   'eligible_floor_frames': len(plan), 'eligible_supplement_frames': len(extra)}
            trace.append(row)
            status('running', 'optimizing the registered floor colors', row)
    result = dict(initial)
    changed = {}
    for key in COLOR_KEYS:
        result[key] = initial[key].index_copy(0, rows.cpu(), patches[key].detach().cpu())
        change = np.flatnonzero((result[key] != initial[key]).reshape(len(xyz), -1).any(dim=1).numpy())
        if not np.isin(change, idx).all():
            raise RuntimeError('The floor update changed color outside the selected Gaussian subset')
        changed[key] = int(len(change))
    if not max(changed.values()):
        raise RuntimeError('No floor colors changed during training')
    save_checkpoint(output, 'scene.pt', result, steps)
    return {'steps': steps, 'seconds': monotonic() - started, 'gaussians': len(xyz), 'editable_gaussians': int(len(idx)),
            'changed_colors': changed, 'eligible_floor_frames': len(plan), 'eligible_supplement_frames': len(extra),
            'checkpoint_sha256': sha256(output / 'scene.pt'), 'training': trace}


@torch.inference_mode()
def evaluate(views, models, floor, cart, output):
    output.mkdir(parents=True)
    renders = {name: {key: value.to(DEVICE) for key, value in model.items()} for name, model in models.items()}
    scores = []
    for index, view in enumerate(views):
        frame = image(view)
        regions = masks(frame, cart)
        focus = full_mask(view, json.dumps(floor, sort_keys=True))
        if focus.sum() >= 800:
            regions['focus'] = focus
        current = {'view': view.name, 'scores': {}, 'pixels': {name: int(mask.sum()) for name, mask in regions.items()}}
        panels = [('Robot RGB', frame.rgb.astype(np.float32) / 255)]
        for name, splats in renders.items():
            image_depth, _ = render(splats, frame)
            data = image_depth.cpu().numpy()
            current['scores'][name] = {key: metric(data, frame, mask) for key, mask in regions.items()}
            panels.append((name, data))
        scores.append(current)
        preview(output / f'{index:02}_{view.name}.png', panels)
    metrics = {}
    for key in ('all', 'floor', 'cart', 'focus'):
        measured = [row for row in scores if key in row['pixels']]
        metrics[key] = {'views': len(measured), 'metrics': {
            name: mean_metrics([row['scores'][name][key] for row in measured]) for name in models} if measured else {}}
    return {'per_view': scores, 'aggregate': metrics}


def validate_holdouts(test, seen, expected):
    if len(test) != expected or any(row.split != 'test' or row.group != 'holdout' for row in test):
        raise ValueError('Expected four separately captured, registered floor test views')
    seen = [np.asarray(row.camera) for row in seen]
    for view in test:
        pose = np.asarray(view.camera)
        if any(near_pose(pose, other) for other in seen):
            raise ValueError(f'Test camera duplicates a known robot viewpoint: {view.name}')
        seen.append(pose)


def run(session, prior, sweep, density, phase, round_name, smoke):
    cfg = read(session / 'floor_color.json')
    cfg['cart_bounds_m'] = read(sweep / 'quality_result/report.json')['cart_bounds_m']
    suffix = 'smoke' if smoke else phase
    output = session / f'{round_name}_{suffix}'
    output.mkdir()

    def status(state, phase_text, info=None):
        write_json(output / 'STATUS.json', {'state': state, 'phase': phase_text, 'smoke': smoke,
                   'updated_at': datetime.now(timezone.utc).isoformat(), **(info or {})})

    try:
        train, old, seen = sensor_views(prior, sweep, density)
        model_path = density / 'cart_result/adaptive/scene.pt'
        if sha256(model_path) != read(density / 'cart_result/report.json')['training']['checkpoint_sha256']:
            raise ValueError('The starting ADC checkpoint failed provenance verification')
        initial = checkpoint(model_path)
        supplement = []
        if round_name == 'supplement':
            supplement = read_manifest(session / 'floor_retake')
            if len(supplement) < 4 or any(row.split != 'train' for row in supplement):
                raise ValueError('Expected four or more floor retake training views')
        if phase == 'fit':
            status('running', 'finding projected floor pixels in the existing robot RGB-D')
            report = fit(initial, train, supplement, cfg, output / 'floor', status, smoke)
            write_json(output / 'report.json', report)
            status('passed', 'floor color checkpoint saved', {'steps': report['steps'], 'editable_gaussians': report['editable_gaussians']})
            return
        refined = checkpoint(session / f'{round_name}_fit/floor/scene.pt')
        if any(not torch.equal(initial[key], refined[key]) for key in initial if key not in COLOR_KEYS):
            raise ValueError('A geometry or opacity tensor differs in the floor-only checkpoint')
        fresh = read_manifest(session / f'{round_name}_views')
        if round_name == 'supplement':
            seen += read_manifest(session / 'primary_views')
        validate_holdouts(fresh, seen + supplement, cfg['validation_count'])
        status('running', 'rendering independent robot floor viewpoints and checking for regressions')
        models = {'current_adc': initial, 'floor_color': refined}
        cart = np.asarray(cfg['cart_bounds_m'])
        regression = evaluate(old, models, cfg['region'], cart, output / 'comparisons/regression')
        independent = evaluate(fresh, models, cfg['region'], cart, output / 'comparisons/fresh_south')
        baseline = read(sweep / 'quality_result/report.json')['fresh_test']['aggregate']['floor']['metrics']['active']['psnr']
        a, b = regression['aggregate'], independent['aggregate']
        focus, old_floor, cart_scores = b['focus'], a['floor']['metrics'], a['cart']['metrics']
        if focus['views'] < cfg['validation_count']:
            raise ValueError('Some test views do not show the registered floor focus')
        gain = focus['metrics']['floor_color']['psnr'] - focus['metrics']['current_adc']['psnr']
        checks = {'floor_regression_psnr': old_floor['floor_color']['psnr'] >= baseline,
                  'fresh_south_floor_gain': gain >= cfg['fresh_psnr_gain_db'],
                  'cart_rgb_preserved': cart_scores['floor_color']['psnr'] >= cart_scores['current_adc']['psnr'] - cfg['cart_psnr_tolerance_db'],
                  'floor_depth_preserved': abs(old_floor['floor_color']['depth_mae_m'] - old_floor['current_adc']['depth_mae_m']) <= .001}
        retake = not checks['floor_regression_psnr'] or not checks['fresh_south_floor_gain']
        write_json(output / 'report.json', {'checks': checks, 'retake_needed': retake, 'floor_gate_db': baseline,
                   'fresh_south_gain_db': gain, 'geometry_preserved': True, 'training_supplement_frames': len(supplement),
                   'regression': regression, 'fresh_south': independent})
        status('passed' if all(checks.values()) else 'review_required', 'floor and cart evaluation completed',
               {'checks': checks, 'retake_needed': retake, 'test_views': len(fresh)})
    except Exception as error:
        status('failed', 'floor color workflow stopped', {'detail': str(error)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('run', 'prior', 'sweep', 'density'):
        parser.add_argument(f'--{argument}', type=Path, required=True)
    parser.add_argument('--phase', choices=('fit', 'score'), required=True)
    parser.add_argument('--round', choices=('primary', 'supplement'), required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.run, args.prior, args.sweep, args.density, args.phase, args.round, args.smoke)
