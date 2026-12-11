"""Compare residual-guided reconstruction with frozen controls on fresh robot viewpoints."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import torch

from server.feature_extraction.gaussian_memory import sha256
from server.feature_extraction.rgbd import write_json
from server.scene_coverage.residuals import load_model, region_ids, rendered, world_samples
from server.scene_coverage.train import extend, fit
from server.twin_update.quality_data import image, read_manifest
from server.twin_update.train_quality import DEVICE, mean_metrics, metric, preview
from tools.scene_coverage.coverage import Coverage, near_pose


REGIONS = {'floor': 1, 'cart': 2}
CONTROLS = ('baseline', 'baseline_extra_steps', 'fixed', 'active')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def masks(frame, cart):
    valid = np.isfinite(frame.depth) & (frame.depth >= .12) & (frame.depth < 24.)
    y, x = np.where(valid & (frame.depth <= 6.))
    region = region_ids(world_samples(frame.depth, frame.camera, frame.intrinsic, y, x), cart)
    result = {'all': valid}
    for label, index in REGIONS.items():
        selected = region == index
        if selected.sum() >= 512:
            focus = np.zeros_like(valid)
            focus[y[selected], x[selected]] = True
            result[label] = focus
    return result


@torch.inference_mode()
def assess(views, models, cart, output):
    output.mkdir(parents=True)
    stack = {key: {name: value.to(DEVICE) for name, value in model.items()} for key, model in models.items()}
    scores = []
    for index, view in enumerate(views):
        frame = image(view)
        tiles = masks(frame, cart)
        row = {'view': view.name, 'pixels': {key: int(mask.sum()) for key, mask in tiles.items()}, 'metrics': {}}
        panels = [('Robot RGB', frame.rgb.astype(np.float32) / 255)]
        for label, model in stack.items():
            prediction, alpha = rendered(model, frame)
            row['metrics'][label] = {key: {**metric(prediction, frame, mask),
                'rendered_fraction': float((alpha[mask] >= .2).mean())} for key, mask in tiles.items()}
            panels.append((label, prediction))
        scores.append(row)
        preview(output / f'{index:02}_{view.name}.png', panels)
    aggregate = {}
    for region in ('all', *REGIONS):
        rows = [row for row in scores if region in row['pixels']]
        aggregate[region] = {'views': len(rows), 'metrics': {
            key: mean_metrics([row['metrics'][key][region] for row in rows]) for key in models} if rows else {}}
    return {'per_view': scores, 'aggregate': aggregate}


def optical(view):
    frame = image(view)
    return frame.depth, frame.camera, frame.intrinsic


def surface_coverage(baseline, additions, tests):
    base = Coverage()
    for view in baseline:
        base.integrate(*optical(view))
    scores = {}
    for label, views in {'baseline': (), **additions}.items():
        coverage = deepcopy(base) if views else base
        for view in views:
            coverage.integrate(*optical(view))
        rows = [coverage.assess(*optical(view)) for view in tests]
        denominator = sum(row['test_surface_voxels'] for row in rows)
        if denominator == 0:
            raise ValueError('No observed surface support in the evaluation range')
        scores[label] = sum(row['strong'] for row in rows) / denominator
    return scores


def validate_views(previous, new, settings):
    baseline = [row for row in previous if row.group == 'baseline' and row.split == 'train']
    additions = {arm: [row for row in views if row.group == arm and row.split == 'train']
                 for arm, views in (('fixed', previous), ('active', previous), ('residual', new))}
    regression = [row for row in previous if row.split == 'test']
    tests = [row for row in new if row.group == 'holdout' and row.split == 'test']
    if (len(baseline) < 240 or len(regression) != 8 or len(tests) != settings['min_holdout_views']
            or len(additions['residual']) + len(tests) != len(new)
            or any(len(views) != settings['shots_per_route'] for views in additions.values())):
        raise ValueError('Missing paired observations or fresh independent test views')
    seen = [np.asarray(row.camera) for row in previous + additions['residual']]
    for row in tests:
        pose = np.asarray(row.camera)
        if any(near_pose(pose, reference) for reference in seen):
            raise ValueError(f'Test camera duplicates a prior or training pose: {row.name}')
        seen.append(pose)
    return baseline, additions, regression, tests


def checks(fresh, coverage):
    results = fresh['aggregate']
    overall = results['all']['metrics']
    residual = overall['residual']
    controls = [overall[arm] for arm in ('baseline_extra_steps', 'fixed', 'active')]
    quality = {'surface_coverage': coverage['residual'] > max(coverage['baseline'], coverage['fixed']),
               'rgb_psnr': residual['psnr'] >= max(row['psnr'] for row in controls) + .2,
               'depth_mae': residual['depth_mae_m'] <= min(row['depth_mae_m'] for row in controls) + .01}
    for label in REGIONS:
        roi = results[label]
        metrics = roi['metrics']
        quality[label] = (roi['views'] >= 2 and metrics['residual']['psnr'] >= metrics['active']['psnr']
                          and metrics['residual']['depth_mae_m'] <= metrics['active']['depth_mae_m'] + .01)
    return quality


def run(session, prior, smoke):
    settings = read(session / 'settings.json')
    capture = read(session / 'capture_report.json')
    diagnostics = read(session / 'diagnostics/report.json')
    output = session / ('quality_smoke' if smoke else 'quality_result')
    output.mkdir()

    def status(state, phase, data=None):
        write_json(output / 'STATUS.json', {'state': state, 'phase': phase, 'smoke': smoke,
                   'updated_at': datetime.now(timezone.utc).isoformat(), **(data or {})})

    try:
        status('running', 'checking data independence and input checkpoints')
        baseline, additions, regression, tests = validate_views(read_manifest(prior / 'input'),
                                                                read_manifest(session / 'quality_input'), settings)
        prior_report = read(prior / 'result/report.json')
        control_hashes = {label: sha256(prior / 'result' / label / 'scene.pt') for label in CONTROLS}
        if any(digest != prior_report['training'][key]['checkpoint_sha256'] for key, digest in control_hashes.items()):
            raise ValueError('The reference checkpoint no longer matches the original comparison')
        if (capture['residual']['state'] != 'passed' or capture['residual']['travel_m'] > settings['travel_limit_m']
                or capture['residual']['non_floor_contacts'] != 0):
            raise ValueError('Residual-guided route did not meet the matched travel or collision conditions')
        models = {label: load_model(prior, label) for label in CONTROLS}
        new = additions['residual']
        cart = np.asarray(diagnostics['cart_bounds_m'])
        steps = 2 if smoke else settings['refine_steps']
        count = 500 if smoke else settings['new_points']
        status('running', 'initializing residual-guided 3DGS with the frozen robot baseline')
        initial = extend(models['baseline'], new[:2] if smoke else new, count)
        training = fit(initial, baseline[:12] if smoke else baseline, new[:2] if smoke else new,
                       steps, output / 'residual', status)
        models['residual'] = torch.load(output / 'residual/scene.pt', map_location='cpu', weights_only=True)['splats']
        if smoke:
            assess(regression[:1], models, cart, output / 'comparisons')
            status('passed', 'CUDA fitting and metric smoke completed')
            return

        status('running', 'measuring fresh independent robot views and floor/cart regions')
        fresh = assess(tests, models, cart, output / 'comparisons')
        regression_scores = assess(regression, models, cart, output / 'comparisons/prior_regression')
        coverage = surface_coverage(baseline, additions, tests)
        decisions = checks(fresh, coverage)
        write_json(output / 'report.json', {'prior_run': prior.name, 'control_checkpoints': control_hashes,
                   'training': training, 'capture': capture, 'fresh_test': fresh, 'prior_regression': regression_scores,
                   'test_surface_coverage': coverage, 'checks': decisions, 'cart_bounds_m': cart.tolist()})
        status('passed' if all(decisions.values()) else 'review_required', 'independent evaluation completed',
               {'checks': decisions, 'test_views': len(tests)})
    except Exception as error:
        status('failed', 'residual-guided refinement or evaluation stopped', {'detail': str(error)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.run, args.prior, args.smoke)
