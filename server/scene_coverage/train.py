"""Train a robot-only 3DGS and compare equal-step refinements with fixed and active views."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from server.feature_extraction.gaussian_memory import sha256
from server.feature_extraction.rgbd import write_json
from server.twin_update.quality_data import context_seeds, image, read_manifest
from server.twin_update.train_quality import DEVICE, mean_metrics, metric, optimize, preview, render, save_checkpoint
from server.twin_update.update_scene import added_splats


def sample_view(views, random):
    frame = image(views[int(random.integers(len(views)))])
    height, width = frame.depth.shape
    dh, dw = min(height, 696), min(width, 928)
    y, x = int(random.integers(height - dh + 1)), int(random.integers(width - dw + 1))
    return frame, (y, y + dh, x, x + dw), None


def fit(initial, baseline, new_views, steps, output, progress):
    rng = np.random.default_rng(42)
    torch.manual_seed(42)

    def sample(random):
        # Share the same baseline replay and fraction of extra observations across both routes.
        use_extra = random.random() < .25
        return sample_view(new_views if new_views and use_extra else baseline, random)

    model, info = optimize(initial, len(initial['means']), sample, steps, progress, output / 'training', rng)
    save_checkpoint(output, 'scene.pt', model, steps)
    return {**info, 'gaussians': len(model['means']), 'checkpoint_sha256': sha256(output / 'scene.pt')}


def seed(views, limit):
    xyz, colors = context_seeds(views, np.empty((0, 3)), limit, np.random.default_rng(19))
    if len(xyz) < 100:
        raise ValueError('Insufficient metric robot sensor points to initialize the 3DGS')
    template = {'means': torch.empty((0, 3)), 'opacities': torch.empty(0),
                'quats': torch.empty((0, 4)), 'scales': torch.empty((0, 3)),
                'sh0': torch.empty((0, 1, 3)), 'shN': torch.empty((0, 15, 3))}
    return added_splats(xyz, colors, template)


def extend(base, views, limit):
    xyz, colors = context_seeds(views, base['means'].numpy(), limit, np.random.default_rng(90))
    if not len(xyz):
        return base
    new = added_splats(xyz, colors, base)
    return {key: torch.cat((value, new[key])) for key, value in base.items()}


@torch.inference_mode()
def compare(views, models, output):
    per_view = []
    for index, view in enumerate(views):
        frame = image(view)
        valid = np.isfinite(frame.depth) & (frame.depth >= .12) & (frame.depth < 24.)
        if valid.sum() < 10000:
            raise ValueError(f'Test viewpoint lacks robot depth support: {view.name}')
        scores, panels = {}, [('Robot RGB', frame.rgb.astype(np.float32) / 255.)]
        for label, model in models.items():
            out, alpha = render({key: value.to(DEVICE) for key, value in model.items()}, frame)
            prediction = out.cpu().numpy()
            scores[label] = {**metric(prediction, frame, valid),
                             'rendered_fraction': float((alpha.cpu().numpy()[valid] >= .2).mean())}
            panels.append((label, prediction))
        per_view.append({'view': view.name, 'valid_pixels': int(valid.sum()), 'scores': scores})
        preview(output / f'{index:02}_{view.name}.png', panels)
    return per_view, {key: mean_metrics([row['scores'][key] for row in per_view]) for key in models}


def main(run, smoke):
    from json import loads

    config = loads((run / 'settings.json').read_text(encoding='utf-8'))
    route = loads((run / 'capture_report.json').read_text(encoding='utf-8'))
    result = run / ('smoke' if smoke else 'result')
    result.mkdir()

    def status(state, phase, extra=None):
        write_json(result / 'STATUS.json', {'state': state, 'phase': phase,
                   'updated_at': datetime.now(timezone.utc).isoformat(), **(extra or {})})

    try:
        status('running', 'checking independent robot data partitions')
        views = read_manifest(run / 'input')
        baseline = [row for row in views if row.split == 'train' and row.group == 'baseline']
        future = {arm: [row for row in views if row.split == 'train' and row.group == arm]
                  for arm in ('fixed', 'active')}
        tests = [row for row in views if row.group == 'holdout' and row.split == 'test']
        camera_size = (config['camera']['width'], config['camera']['height'])
        if (route['state'] != 'passed' or len(baseline) != route['baseline_frames']
                or not all(len(rows) == config['shots_per_route'] for rows in future.values())
                or len(tests) != config['min_holdout_views'] or len(views) != len(baseline) + len(tests) +
                sum(map(len, future.values())) or any((dict(row.k)['width'], dict(row.k)['height']) != camera_size
                                                    for row in views)):
            raise ValueError('The manifest does not match the high-resolution robot survey protocol')

        baseline_steps, refine_steps = config['baseline_steps'], config['refine_steps']
        points, added_points = config['baseline_points'], config['new_points']
        if smoke:
            baseline, tests = baseline[:12], baseline[12:13]
            future = {arm: rows[:2] for arm, rows in future.items()}
            points, added_points, baseline_steps, refine_steps = 3000, 500, 2, 2

        status('running', 'seeding the full warehouse from registered robot optical depth',
               {'baseline_frames': len(baseline), 'planned_steps': baseline_steps})

        def train(label, initial, extras, steps):
            def hook(state, phase, data):
                status(state, phase, {'model': label, **data})

            fit_info[label] = fit(initial, baseline, extras, steps, result / label, hook)
            return torch.load(result / label / 'scene.pt', map_location='cpu', weights_only=True)['splats']

        fit_info = {}
        models = {'baseline': train('baseline', seed(baseline, points), [], baseline_steps)}
        base = models['baseline']
        models['baseline_extra_steps'] = train('baseline_extra_steps', base, [], refine_steps)
        for arm, rows in future.items():
            status('running', 'adding robot-supported initial splats', {'model': arm})
            models[arm] = train(arm, extend(base, rows, added_points), rows, refine_steps)

        status('running', 'rendering the withheld robot viewpoints')
        previews = result / 'comparisons'
        previews.mkdir()
        per_view, metrics = compare(tests, models, previews)
        coverage = {label: sum(row['strong'] for row in rows) / sum(row['test_surface_voxels'] for row in rows)
                    for label, rows in route['test_coverage'].items()}
        report = {'training': fit_info, 'baseline_frames': len(baseline), 'test_views': len(tests),
                  'added_frames': {arm: len(rows) for arm, rows in future.items()},
                  'metrics': metrics, 'per_view': per_view, 'strong_coverage': coverage, 'routes': route}
        write_json(result / 'report.json', report)
        active, fixed, control = (metrics[arm] for arm in ('active', 'fixed', 'baseline_extra_steps'))
        improved = (coverage['active'] > max(coverage['fixed'], coverage['baseline'])
                    and active['psnr'] >= max(fixed['psnr'], control['psnr']) + .2
                    and active['depth_mae_m'] <= min(fixed['depth_mae_m'], control['depth_mae_m']) + .01)
        status('passed' if improved or smoke else 'review_required', 'held-out coverage and rendered quality measured',
               {'evaluation_passed': improved, 'test_views': len(tests), 'smoke': smoke})
    except Exception as error:
        status('failed', 'training or independent evaluation stopped', {'detail': str(error)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    options = parser.parse_args()
    main(options.run, options.smoke)
