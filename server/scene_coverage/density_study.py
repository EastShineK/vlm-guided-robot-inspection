"""Measure density control with the existing robot images and with cart supplements."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from server.feature_extraction.gaussian_memory import sha256
from server.feature_extraction.rgbd import write_json
from server.scene_coverage.adaptive import fit_adaptive
from server.scene_coverage.quality_refinement import assess, read
from server.scene_coverage.residuals import load_model
from server.scene_coverage.train import extend
from server.twin_update.quality_data import read_manifest
from tools.scene_coverage.coverage import near_pose


def checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True)['splats']


def run(session, prior, sweep, arm, smoke):
    stage = 'density' if arm == 'compare' else 'cart'
    output = session / (f'{stage}_smoke' if smoke else f'{stage}_result')
    output.mkdir()

    def status(state, phase, info=None):
        write_json(output / 'STATUS.json', {'state': state, 'phase': phase, 'smoke': smoke,
                   'updated_at': datetime.now(timezone.utc).isoformat(), **(info or {})})

    try:
        status('running', 'loading the frozen robot checkpoints and sensor partitions')
        previous = read_manifest(prior / 'input')
        latest = read_manifest(sweep / 'quality_input')
        baseline = [row for row in previous if row.group == 'baseline' and row.split == 'train']
        extra = [row for row in latest if row.group == 'residual' and row.split == 'train']
        settings = read(sweep / 'settings.json')
        reference_report = read(sweep / 'quality_result/report.json')
        frozen = sweep / 'quality_result/residual/scene.pt'
        if sha256(frozen) != reference_report['training']['checkpoint_sha256']:
            raise ValueError('The fixed-density control checkpoint does not match its report')
        baseline_count = read(prior / 'capture_report.json')['baseline_frames']
        if not baseline or len(baseline) != baseline_count or len(extra) != settings['shots_per_route']:
            raise ValueError('The controlled density comparison requires the original robot frames')
        base = load_model(prior, 'baseline')
        initial = extend(base, extra, settings['new_points'])
        if len(initial['means']) != reference_report['training']['gaussians']:
            raise ValueError('The adaptive and fixed-density runs did not start with the same number of splats')
        cart = np.asarray(reference_report['cart_bounds_m'])
        repeats = [row for row in latest if row.split == 'test']
        observations, fresh = [], []
        if arm == 'cart':
            additions = read_manifest(session / 'cart_input')
            observations = [row for row in additions if row.split == 'train' and row.group == 'residual']
            fresh = [row for row in additions if row.split == 'test' and row.group == 'holdout']
            if len(observations) < 4 or len(fresh) < 4:
                raise ValueError('Need four or more new cart train frames and four independent test frames')
            seen = [np.asarray(row.camera) for row in previous + latest + observations]
            for row in fresh:
                pose = np.asarray(row.camera)
                if any(near_pose(pose, other) for other in seen):
                    raise ValueError(f'New cart holdout is too close to another viewpoint: {row.name}')
                seen.append(pose)
        steps = 4 if smoke else settings['refine_steps']
        training = fit_adaptive(initial, baseline, extra + observations, steps, output / 'adaptive', status, smoke=smoke)
        models = {'fixed_density': checkpoint(frozen)}
        if arm == 'cart' and not smoke:
            models['adc_same_images'] = checkpoint(session / 'density_result/adaptive/scene.pt')
        models['adc' if arm == 'compare' else 'adc_extra_cart'] = checkpoint(output / 'adaptive/scene.pt')
        status('running', 'rendering robot test images for the density comparison')
        if smoke:
            assess(repeats[:1], models, cart, output / 'comparisons')
            status('passed', 'CUDA clone/split/prune smoke completed', {'gaussians': training['gaussians']})
            return
        regression = assess(repeats, models, cart, output / 'comparisons/regression')
        new_scores = assess(fresh, models, cart, output / 'comparisons/new_robot_views') if fresh else None
        write_json(output / 'report.json', {'mode': arm, 'same_image_frames': {'baseline': len(baseline), 'residual': len(extra)},
                   'additional_cart_frames': len(observations), 'training': training, 'regression': regression,
                   'new_robot_test': new_scores, 'reference_runs': {'prior': prior.name, 'sweep': sweep.name}})
        status('passed', 'density comparison artifacts saved', {'regression_views': len(repeats), 'new_test_views': len(fresh),
               'gaussians': training['gaussians']})
    except Exception as error:
        status('failed', 'density training or evaluation stopped', {'detail': str(error)})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--sweep', type=Path, required=True)
    parser.add_argument('--arm', choices=('compare', 'cart'), required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    run(args.run, args.prior, args.sweep, args.arm, args.smoke)
